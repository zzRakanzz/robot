"""Relate co-linear carriage motion to opportunities for simultaneous work."""
from dataclasses import replace
from itertools import combinations
import numpy as np


def base_windows(paths, physical, geometry, margin=.007):
    """Diagnose pairs with no possible simultaneous dispensing on this clock.

    In this backend BASE is one common convex part. For two identical
    orientations on the same line, its separation is an even, monotone
    function of centre offset. Piecewise-linear E1 extrema occur at knots.
    The centre positions below are in vehicle X, not controller E1.
    """
    def world(a,rail):
        return a.base_zero[0,3]+a.rail_sign*rail
    def extent(r):
        p=paths[r]
        x=np.asarray(p['q7'])[:,0]
        at={t:i for i,t in enumerate(p['time_s'])}
        runs=[x[at[e['start']]:at[e['end']]+1] for e in p['events'] if e['phase']=='glue']
        if not runs:return
        vals=world(physical[r],np.concatenate(runs))
        return [float(vals.min()),float(vals.max())]
    def threshold(arm):
        # Translate a copy of the base, independently of actual travel.
        # Neither this probe nor the derived preference is a command.
        def placed(offset):
            q=np.zeros(arm.axis_count)
            q[0]=offset/arm.rail_sign
            pose=geometry.pose(arm,q)
            return replace(pose,parts=(next(v for v in pose.parts if v.name=='BASE'),))
        fixed=placed(0.)
        body=fixed.parts[0]
        lo=0.
        hi=float(body.hi[0]-body.lo[0])+2*margin
        while hi-lo>1.e-6:
            mid=(lo+hi)/2
            if geometry.pair_clearance(fixed,placed(mid)).distance_m<margin:lo=mid
            else:hi=mid
        return lo,hi
    if not 0<margin<=geometry.cap_m:raise ValueError('Invalid base clearance')
    active={r:extent(r) for r in paths}
    rows=[]
    for i,j in combinations(sorted(paths),2):
        a,b=physical[i],physical[j]
        if not a.rail_sign or not b.rail_sign or not active[i] or not active[j]:continue
        if not (np.array_equal(a.base_zero[:3,:3],b.base_zero[:3,:3]) and
                np.array_equal(a.base_zero[1:3,3],b.base_zero[1:3,3])):continue
        xi,xj=active[i],active[j]
        available=max(xi[1]-xj[0],xj[1]-xi[0])
        lo,hi=threshold(a)
        row=dict(pair=[i,j],axis_x_m=[xi,xj],margin_m=margin,required_offset_m=hi,
                 maximum_offset_m=available,blocked=available<lo,preferred_e1_m={})
        rows.append(row)
        if not row['blocked']:continue
        for r,s in ((i,j),(j,i)):
            model=physical[r]
            lower,upper=model.axis_bounds[0]
            target=[]
            # Each side is considered from its own registered rail endpoints.
            for sign in (-1,1):
                point=active[s][0 if sign<0 else 1]+sign*(hi+.002)
                rail=float((point-model.base_zero[0,3])/model.rail_sign)
                if lower<=rail<=upper:target.append(rail)
            if target:row['preferred_e1_m'][r]=target
    return rows


def relocate_blocked_pair(fleet,windows,arms,curves,required_time,speed_ok,clearance,
                          pose,distance,air,glue,*,limit,forecast=None,predict=None,progress=None):
    """Relocate whole dispensing strokes when no start delay can separate bases."""
    from .rail_clearance import shift_stroke,stretch_joins
    from .rail_coordination import review_shift
    from .window_schedule import _slice,select_windows,schedule_windows,_split_window
    from .fleet_repair import check_peers
    from .shift_forecast import command_at
    paths=fleet['paths']
    trials=[]
    for pair in windows:
        for r,targets in pair['preferred_e1_m'].items():
            p=paths[r]
            for i,e in enumerate(p['events']):
                if e['phase']!='glue':continue
                x=command_at(p,(e['start']+e['end'])/2)['q7'][0]
                # Leave a second option two 20 mm rail increments farther
                # out, in case the adjacent link overhangs the base.
                for target in targets:
                    for rail in (target,target+np.sign(target-x)*.04):
                        lo,hi=arms[r,e['tool']].axis_bounds[0]
                        if lo<=rail<=hi:
                            trials.append((abs(rail-x)/(e['end']-e['start']),r,i,float(rail)))
    attempts=[]
    def strip(p):
        e=p['events'][0]
        if e['phase']=='wait' and all(tuple(q)==tuple(p['q7'][0])
                for q in p['q7'][:p['time_s'].index(e['end'])+1]):
            return _slice(p,e['end'],p['time_s'][-1])
        return p
    for rank,(_,r,i,rail) in enumerate(sorted(set(trials))[:limit]):
        p=paths[r]
        e=p['events'][i]
        t=e['tool']
        arm=arms[r,t]
        item=dict(robot=r,task=e['task'],tool=t,rail_m=rail,stage='ik')
        attempts.append(item)
        if progress:progress(dict(item,rank=rank+1))
        changed=shift_stroke(p,i,arm,rail)
        if changed is None:continue
        a,b=(p['time_s'].index(e[k]) for k in ('start','end'))
        item['stage']='static'
        if not all(clearance(r,t,changed['q7'][j])>=.001 for j in ((a+b)//2,a,b)):continue
        item['stage']='duration'
        changed=stretch_joins(changed,i,lambda t,x,y:required_time(r,t,x,y))
        if changed is None:continue
        case={s:strip(changed if s==r else path)for s,path in paths.items()}
        graph=select_windows(case,pose,distance,limit=12,predict=predict)
        item.update(stage='window',midpoint_groups=graph['compatible_groups'])
        if not graph['accepted']:continue
        item['stage']='stroke'
        review=review_shift(changed,i,arm,curves[e['task']],lambda t,z:clearance(r,t,z),
                            lambda *args:speed_ok(r,*args),air,glue)
        if not review:continue
        accepted=[]
        for candidate in graph['accepted']:
            _,block,_,_=_split_window(case,candidate['tasks'])
            report=check_peers(block,pose,distance,step=.025)
            if report['passed']:
                accepted.append(dict(candidate,report=report))
        item.update(review,stage='local_only',local_windows=accepted)
        if not accepted:continue
        graph['accepted']=accepted
        result=schedule_windows(fleet,graph,pose,distance,reviewed_chains=case,forecast=forecast)
        item['schedule_trials']=graph['schedule_trials']
        if result is fleet:continue
        proof=check_peers(result['paths'],pose,distance,step=.025)
        if proof['passed']:
            item['stage']='joint'
            return dict(result,report=proof),attempts
    return fleet,attempts
