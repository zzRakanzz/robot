"""Wrist branches and clock repair for a registered 6R arm on one prismatic rail.

A branch or connecting hypothesis never implies acceptance. Reuse only
in-job traces. The solver runs recover_trip with full static and speed checks
before inserting an excursion. The scheduler only changes idle time at park.
"""
import itertools
import math
from .window_schedule import _slice, _join
from .fleet_launch import delayed
from .fleet_repair import check_peers
from .insertions import _check_clock
import numpy as np
from itertools import product
from scipy.spatial import cKDTree
from .opening_modes import dry_indices
from math import pi,ceil,floor
from scipy.spatial.transform import Rotation

def branches(line,arm):
    q=np.asarray(line,float)
    yield (0,0,0),q
    if q.shape[1]!=7:return
    bounds=arm.axis_bounds
    # Only a spherical wrist with orthogonal consecutive axes has the half-turn symmetry.
    a,b,c=np.asarray(arm.axes[-3:])
    p,m,s=np.asarray(arm.pivots[-3:])
    flip=(abs(a@b)<1e-9 and abs(c@b)<1e-9 and
          np.linalg.norm(np.cross(m-p,a))+np.linalg.norm(np.cross(m-s,c))<1e-8)
    for sign in range(2 if flip else 1):
        v=q.copy()
        if sign:v[:,5]*=-1
        if v[:,5].min()<bounds[5,0] or v[:,5].max()>bounds[5,1]:continue
        def offsets(j):
            first=ceil(((bounds[j,0]-q[:,j].min())/pi-sign)/2)
            last=floor(((bounds[j,1]-q[:,j].max())/pi-sign)/2)
            return [sign+2*k for k in range(first,last+1)]
        for i,j in product(offsets(4),offsets(6)):
            if i==j==0:continue
            x=v.copy()
            x[:,4]+=pi*i
            x[:,6]+=pi*j
            if (x<bounds[:,0]).any() or (x>bounds[:,1]).any():continue
            if not all(np.allclose(arm.tool(y),arm.tool(z),atol=1e-9,rtol=0) for y,z in zip(q,x)):continue
            yield (i,sign,j),x


def candidates(fleet,sources,arms,allowed,speeds):
    """Rank whole-stroke wrist alternatives by a lower bound on connection time."""
    anchors={}
    for r in fleet:
        ids=dry_indices(fleet[r])
        if len(ids):
            states=np.asarray(fleet[r]['q7'])[ids]
            anchors[r]=(states,cKDTree(states/speeds))
    allrows=[]
    for rec in sources:
        k,r,t=rec['task'],rec['robot'],rec['tool']
        if r not in allowed[k] or r not in anchors:continue
        a=arms[r,t]
        pr=rec['process']
        states,tree=anchors[r]
        for ident,line in branches(pr['q7'],a):
            D,H=tree.query(line/speeds,p=np.inf,k=list(range(1,min(24,len(states))+1)))
            picked=[]
            for u in np.argsort(D,axis=None):
                j,m=np.unravel_index(u,D.shape)
                x,y=states[H[j,m]],line[j]
                if any(np.linalg.norm((x-p)/speeds)<.065 and np.linalg.norm((y-q)/speeds)<.035 for p,q in picked):continue
                allrows.append(dict(task=k,robot=r,tool=t,index=int(j),offset=ident,dist=float(D[j,m]),anchor=x.tolist(),
                        process=dict(pr,q7=line.tolist()),rank=len(picked)))
                picked.append((x,y))
                if len(picked)>=2:break
    return sorted(allrows,key=lambda x:x['dist']+.17*x['rank'])


def _split(p):
    first=0.
    time=p['time_s']
    for e in p['events']:
        if e['phase']!='wait' or e.get('task'):continue
        i,j=time.index(e['start']),time.index(e['end'])
        if any(tuple(q)!=tuple(p['q7'][0]) for q in p['q7'][i:j+1]):continue
        if e['start']>first:yield _slice(p,first,e['start'])
        first=e['end']
    if first<time[-1]:yield _slice(p,first,time[-1])


def reschedule(paths, pose, distance, *, horizon_s, max_rounds, step_s=.5, margin_m=.007):
    """Minimize last finish over candidate launch offsets for fixed routes.

    The input must have completed each static route check. Untagged waits
    at the initial park must be discretionary. An exhausted budget returns
    None. Only return after the final all-pairs check. Times are in seconds.
    """
    from ortools.sat.python import cp_model
    if not (horizon_s>0 and max_rounds>0 and step_s>=.0001 and margin_m>=.007):
        raise ValueError('Expected positive limits and at least 7 mm clearance')
    items=[]
    for key,p in sorted(paths.items()):
        _check_clock(p)
        if tuple(p['q7'][0])!=tuple(p['q7'][-1]):
            raise ValueError('Paths must return to their own park')
        parts=list(_split(p))
        if not parts:parts=[p]
        items.extend((key,part)for part in parts)
    tick=step_s
    if not math.isclose(tick*10000, round(tick*10000),abs_tol=1e-9,rel_tol=0.):
        raise ValueError("Use multiples of 0.1 milliseconds")
    cap=horizon_s
    lengths=[p['time_s'][-1] for _,p in items]
    if max(lengths)>cap:return None
    # A simultaneous conflict excludes that pair of relative starts only.
    n=len(items)
    byrobot={a:[i for i in range(n) if items[i][0]==a]for a in sorted(paths)}
    cache={}
    def reconstruct(starts):
        out={}
        for rb,indices in byrobot.items():
            parts=[]; t=0.
            for i in indices:
                _,p=items[i]
                parts.append(delayed(p,starts[i]*tick-t))
                t=starts[i]*tick+lengths[i]
            out[rb]=_join(parts)
        return out
    from functools import lru_cache
    @lru_cache(maxsize=None)
    def test_pair(i,j,delta):
        a,p=items[i];b,h=items[j]
        shift=tick*delta
        lo,hi=max(0.,shift),min(lengths[i],lengths[j]+shift)
        if hi<lo:return True
        def group(key,p):
            if key not in cache:
                t=p['time_s']
                q=np.asarray(p['q7'])
                times=np.arange(0,t[-1],tick/4)
                cache[key]=[pose(items[key][0],x)for x in np.column_stack([np.interp(times,t,c)for c in q.T])]
            return cache[key]
        A=group(i,p);B=group(j,h);gap=4*delta
        for h in range(max(gap,0),min(len(A),len(B)+gap)):
            if distance(A[h],B[h-gap])<margin_m:return False
        return True
    m=cp_model.CpModel()
    S=[m.new_int_var(0,int((cap-d)/tick),str(i))for i,d in enumerate(lengths)]
    end=m.new_int_var(0,math.ceil(cap*10000),'end')
    for i,d in enumerate(lengths):m.add(S[i]*round(tick*10000)+round(10000*d)<=end)
    for indices in byrobot.values():
        for i,j in zip(indices,indices[1:]):m.add(S[j]>=S[i]+math.ceil(lengths[i]/tick))
    m.minimize(end*(1+n*math.ceil(cap/tick))+sum(S))
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    banned=set()
    for it in range(max_rounds):
        if solver.solve(m)!=cp_model.OPTIMAL:break
        starts=[solver.value(v)for v in S]
        conflicts=[]
        for i,j in itertools.combinations(range(n),2):
            if items[i][0]==items[j][0]:continue
            d=starts[j]-starts[i]
            if (i,j,d)in banned:raise RuntimeError('cut')
            if not test_pair(i,j,d):conflicts.append((i,j,d))
        if not conflicts:
            paths=reconstruct(starts)
            report=check_peers(paths,pose,distance,step=.025,margin=margin_m)
            if report['passed']:
                return dict(paths=paths,report=report,starts=starts,step=tick,rounds=it+1,offset_cuts=len(banned))
            at=report['time_s']
            ix=[next((i for i in byrobot[rb]if starts[i]*tick<=at<=starts[i]*tick+lengths[i]),None) for rb in report['pair']]
            if None in ix:
                m.add_forbidden_assignments(S,[starts])
                continue
            i,j=sorted(ix)
            conflicts.append((i,j,starts[j]-starts[i]))
        for i,j,d in conflicts:
            m.add(S[j]-S[i]!=d)
            banned.add((i,j,d))
    return None


def tips(arm,q):
    # Rotate the mounted point backwards around the six CAD pivots.
    point=(arm.mount[:3,:3]@(arm.physical_tip+arm.virtual_extension_m*arm.spray_axis)+arm.mount[:3,3])
    for j in range(5,-1,-1):
        rot=Rotation.from_rotvec(q[:,j+1,None]*arm.axes[j])
        point=rot.apply(point-arm.pivots[j])+arm.pivots[j]
    out=point@arm.base_zero[:3,:3].T+arm.base_zero[:3,3]
    out[:,0]+=arm.rail_sign*q[:,0]
    return out

def spatial_candidates(fleet,sources,arms,allowed,speeds):
    """Prefer nearby virtual outlets and low mid-edge Cartesian deviation."""
    cache={}
    allrows=[]
    for rec in sources:
        k,r,t=rec['task'],rec['robot'],rec['tool']
        if r not in allowed[k] or r not in fleet:continue
        arm=arms[r,t]
        if (r,t)not in cache:
            ids=dry_indices(fleet[r])
            if not len(ids):continue
            states=np.unique(np.asarray(fleet[r]['q7'])[ids],axis=0)
            xyz=tips(arm,states)
            cache[r,t]=(states,xyz,cKDTree(xyz))
        states,xyz,tree=cache[r,t]
        pr=rec['process']
        P=np.array(pr['q7'])
        goal=tips(arm,P)
        # Keep different portions of a stroke even when nodes are very dense.
        J=np.unique(np.linspace(0,len(P)-1,min(9,len(P)),dtype=int))
        D,H=tree.query(goal[J],k=list(range(1,min(160,len(states))+1)))
        ids=H.ravel()
        ix=np.repeat(J,H.shape[1])
        X=states[ids]
        shortlist=[]
        for ident,line in branches(P,arm):
            Y=line[ix]
            lower=np.max(np.abs(Y-X)/speeds,axis=1)
            drift=np.linalg.norm(tips(arm,(X+Y)/2)-(xyz[ids]+goal[ix])/2,axis=1)
            side=np.linalg.norm(tips(arm,.25*X+.75*Y)-(.25*xyz[ids]+.75*goal[ix]),axis=1)
            score=D.ravel()+3*np.maximum(drift,side)+.08*lower
            chosen=[]
            for j in np.argsort(score):
                if any(np.linalg.norm((X[j]-X[m])/speeds)<.11 and np.linalg.norm((Y[j]-Y[m])/speeds)<.05 for m in chosen):continue
                shortlist.append((float(score[j]),ident,int(ix[j]),line,X[j],Y[j],float(lower[j]),float(D.ravel()[j]),float(drift[j])))
                chosen.append(j)
                if len(chosen)>=5:break
        kept=[]
        for score,ident,j,line,x,y,dist,d,mid in sorted(shortlist,key=lambda item:item[0]):
            if any(np.linalg.norm((x-p)/speeds)<.11 and np.linalg.norm((y-q)/speeds)<.05 for p,q in kept):continue
            allrows.append(dict(task=k,robot=r,tool=t,index=j,offset=ident,dist=dist,anchor=x.tolist(),score=score,
                   tip_m=d,mid_m=mid,process=dict(pr,q7=line.tolist()),rank=len(kept)))
            kept.append((x,y))
            if len(kept)>=4:break
    return sorted(allrows,key=lambda v:(v['rank'],v['score'],v['task']))


def _retime_trip(trip, robot, arms, speeds, air_speed, speed_ok, dry):
    """Keep valve-on timing and the exact geometric locus of every air edge."""
    from .air_profile import _changes, _rebuild
    times = trip['time_s']
    q = np.asarray(trip['q7'])
    node = {t:i for i,t in enumerate(times)}
    changed = {}
    for event in trip['events']:
        if event['phase'] == 'glue':
            continue
        for i in range(node[event['start']], node[event['end']]):
            dt = times[i+1] - times[i]
            new = dry(robot, event['tool'], q[i], q[i+1], dt)
            if new < dt:
                changed[i] = ([q[i+1].tolist()], np.array([new]))
    fresh = _rebuild(trip, changed, 0., times[-1])
    split = _changes({robot:fresh}, arms, speeds, air_speed, speed_ok)[robot]
    return _rebuild(fresh, split, 0., fresh['time_s'][-1])


def _approaches(paths, sources, arms, allowed, speeds, limit):
    """Bound work per pending task. Try two rankings without testing duplicate edges."""
    from collections import Counter
    attempts = Counter()
    seen = set()
    for method, propose in [('spatial', spatial_candidates), ('joint_time', candidates)]:
        for item in propose(paths, sources, arms, allowed, speeds):
            k = item['task']
            if attempts[k] >= limit:
                continue
            key = (k, item['robot'], item['tool'], tuple(item['anchor']), item['index'],
                   np.asarray(item['process']['q7'], dtype='<f8').tobytes(),
                   np.asarray(item['process']['source_u'], dtype='<f8').tobytes())
            if key in seen:
                continue
            seen.add(key)
            attempts[k] += 1
            yield method, item


def recover_strokes(paths, pending, traces, arms, allowed, speeds, clearance, duration,
                    *, air_speed, speed_ok, pose, distance, limit, notify=None):
    """Reconnect complete, unassigned strokes from this run before wider entry search.

    Every trip is checked on the reference curve and in the full static scene.
    The common schedule is a proposal until its all-pairs check passes.
    """
    from .insertions import insert_trip, unassigned_park
    from .route_recovery import recover_trip
    from .solo_timing import air_duration

    if not pending or not limit:
        return None
    sources = []
    seen = set()
    for trace in traces:
        k, r, t = trace['task'], trace['robot'], trace['tool']
        if (k not in pending or r not in allowed[k] or (r,t) not in arms or r not in paths
                or unassigned_park(paths[r]) or not trace.get('process')):
            continue
        pr = trace['process']
        key = (k,r,t,np.asarray(pr['q7'],dtype='<f8').tobytes(),
               np.asarray(pr['source_u'],dtype='<f8').tobytes())
        if key not in seen:
            sources.append(trace)
            seen.add(key)
    if not sources:
        return None
    indices = {}
    for r, p in paths.items():
        by_pose = {}
        for i in dry_indices(p):
            by_pose.setdefault(tuple(p['q7'][i]), int(i))
        indices[r] = by_pose
    selected = {}
    dry = air_duration(arms, speeds[0], speeds[1:], air_speed, speed_ok, min_edge_s=.03)
    for method, v in _approaches(paths, sources, arms, allowed, speeds, limit):
        k, r, t = v['task'], v['robot'], v['tool']
        if k in selected:
            continue
        pr, j = v['process'], v['index']
        start = np.asarray(v['anchor'])
        i = indices[r][tuple(start)]
        end = np.asarray(pr['q7'][j])
        info = dict(task=k, robot=r, tool=t, approach=method, anchor=i,
                    wrist_offset=list(v['offset']), stroke_knot=int(j))
        if notify:
            notify(dict(info, stage='wrist_probe'))
        if any(not clearance(r,t,start+u*(end-start)) >= .001
               for u in (1.,.5,.25,.75,.1,.9,.375,.625,.125,.875)):
            continue
        seed = dict(robot=r, tool=t, bridges=[dict(index=i, u=pr['source_u'][j], via=[])])
        trial = recover_trip(k, pending[k], paths[r], arms[r,t], seed,
                             lambda q: clearance(r,t,q), lambda a,b,on: duration(r,t,a,b,on),
                             anchors=0, process_hint=pr,
                             clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
        if trial['stage'] != 'static_pass':
            if notify:
                notify(dict(info,stage='stroke_rejected',reason=trial['stage']))
            continue
        trip = _retime_trip(trial['trip'], r, arms, speeds, air_speed, speed_ok, dry)
        selected[k] = (dict(info, samples=trial['samples']), trip)
        if notify:
            notify(dict(info,stage='stroke_static_pass'))
    if not selected:
        return None

    # All anchors were identified on the same clock. Insert from the tail so
    # each still refers to exactly the same dry node when reached.
    proposal = dict(paths)
    for row, trip in sorted(selected.values(), key=lambda pair: -pair[0]['anchor']):
        r = row['robot']
        proposal[r] = insert_trip(proposal[r], trip, row['anchor'])
    horizon = sum(p['time_s'][-1] for p in proposal.values()) + len(selected)
    result = reschedule(proposal, pose, distance, horizon_s=horizon, max_rounds=32*limit)
    return dict(schedule=result, selected=selected)
