"""Close the loop between dispensing windows and carriage clearance."""
from functools import lru_cache
from itertools import islice
import numpy as np
from .align_blocks import overlap
from .pack_pair import pack_pair
from .fleet_repair import check_peers, _sample_peers
from .rail_clearance import separate_bases,stretch_joins
from .shift_forecast import command_at


def opportunities(paths, duration):
    """Pack adjacent beads against actual dispensing intervals of all peers."""
    base=overlap(paths)
    for r,p in paths.items():
        es=p['events']
        jobs=[i for i,e in enumerate(es) if e['phase']=='glue']
        for i,j in zip(jobs,jobs[1:]):
            if i==0 or es[i-1]['phase']!='wait':continue
            if not any(e['phase']=='wait' for e in es[i+1:j]):continue
            low,high=es[i-1]['start'],es[i]['start']
            starts={high}
            for peer,v in paths.items():
                if peer==r:continue
                starts.update(e['start'] for e in v['events']
                              if e['phase']=='glue' and low<e['start']<=high)
            for start in sorted(starts):
                q=pack_pair(p,i,j,start,lambda *args:duration(r,*args))
                if q is None:continue
                proposal=dict(paths)
                proposal[r]=q
                score=overlap(proposal)
                if score>base+1e-6:
                    yield score,r,es[i]['task'],es[j]['task'],proposal


def review_shift(p,index,arm,curve,clearance,speed_ok,air,glue):
    """Qualify every changed command edge, including both dry joins."""
    e=p['events'][index]
    a,b=[p['time_s'].index(e[k]) for k in ('start','end')]
    goal=np.asarray(curve,float)
    u=goal[:-1]
    v=np.diff(goal,axis=0)
    length2=np.maximum((v*v).sum(1),1.e-18)
    worst=0.
    samples=0
    for i in range(a-1,b+1):
        x,y=np.asarray(p['q7'][i:i+2])
        gun=a<=i<b
        dt=p['time_s'][i+1]-p['time_s'][i]
        tool=p['events'][index-1 if i<a else index+1 if i==b else index]['tool']
        if not speed_ok(tool,x,y,dt,glue if gun else air):return None
        d=abs(y-x)
        n=int(np.ceil(max(2,dt/(.005 if gun else .025),d[0]/(.001 if gun else .004),
                          max(d[1:])/(.002 if gun else .01))))
        for z in np.linspace(x,y,n+1):
            if not clearance(tool,z)>=.001:return None
            samples+=1
            if gun:
                pt=arm.process_point(z)[0]
                w=np.clip(((pt-u)*v).sum(1)/length2,0.,1.)
                err=float(np.linalg.norm(pt-u-w[:,None]*v,axis=1).min())
                if not err<=.0015:return None
                worst=max(worst,err)
    return dict(samples=samples,max_error_m=worst)


def coordinate_rails(fleet,arms,curves,speeds,air,glue,speed_ok,clearance,pose,distance,
                     *,forecast=None,limit=8,progress=None):
    """Improve simultaneous dispensing without delaying the fleet finish."""
    if not fleet['report']['passed']:raise ValueError('Unverified input schedule')
    original=fleet['paths']
    if len(original)<2:return fleet
    @lru_cache(None)
    def certified(r,t,x,y,dt):
        arm=arms[r,t]
        v=np.subtract(y,x)
        peak=max(np.linalg.norm(arm.point_and_jacobian(x+u*v)[2]@v) for u in np.linspace(0.,1.,13))
        d=1.025*max(.002,np.max(abs(v)/speeds),peak/air)
        while d<dt:
            if speed_ok(r,t,x,y,float(d),air):return float(d)
            d*=1.08
        return dt
    def duration(r,t,x,y,dt):return certified(r,t,tuple(x),tuple(y),dt)
    rows=sorted(opportunities(original,duration),key=lambda x:-x[0])
    for score,r,first,second,paths in rows[:limit]:
        p=paths[r]
        first_e,second_e=[e for e in p['events'] if e['phase']=='glue' and e['task'] in (first,second)]
        end=next(e['end'] for e in original[r]['events'] if e['phase']=='glue' and e['task']==second)
        probe=np.arange(first_e['start'],end,.05)
        result=_sample_peers(paths,pose,distance,.007,probe)
        if result['passed']:result=check_peers(paths,pose,distance)
        meta=dict(packed=[first,second],robot=r,old_s=overlap(original),new_s=score)
        if result['passed']:return dict(fleet,paths=paths,report=result,rail_coordination=meta)
        if r not in result['pair']:continue
        peer=next(k for k in result['pair'] if k!=r)
        at=result['time_s']
        other=paths[peer]
        idx=next((i for i,e in enumerate(other['events']) if e['phase']=='glue' and e['start']<=at<e['end']),None)
        if idx is None:continue
        e=other['events'][idx]
        refs=[pose(r,command_at(p,s)['q7']) for s in (at,second_e['start'],second_e['end'])]
        arm=arms[peer,e['tool']]
        def gap(q,y):return distance(pose(peer,np.asarray(q)),y)
        ranked=[]
        horizon=max(v['time_s'][-1] for v in original.values())
        def join_time(tool,x,y):
            return duration(peer,tool,x,y,horizon)
        for shifted in islice(separate_bases(other,idx,arm,refs,gap),3):
            shifted=stretch_joins(shifted,idx,join_time)
            if shifted is None or shifted['time_s'][-1]>horizon:continue
            test=dict(paths)
            test[peer]=shifted
            if overlap(test)<=meta['old_s']+1.e-6:continue
            risk=forecast(test,result['pair'],at) if forecast else None
            j=other['time_s'].index(e['start'])
            rail=shifted['q7'][j][0]
            ranked.append((risk,abs(rail-other['q7'][j][0]),rail,test))
        for risk,_,rail,test in sorted(ranked,key=lambda x:(x[0] if x[0] is not None else 1.,x[1])):
            info=dict(meta,shifted_robot=peer,shifted_task=e['task'],rail_m=rail,
                      new_s=overlap(test),added_air_s=test[peer]['time_s'][-1]-other['time_s'][-1],
                      conflict_s=at,forecast=risk)
            if progress:progress(info)
            if not _sample_peers(test,pose,distance,.007,probe)['passed']:continue
            review=review_shift(test[peer],idx,arm,curves[e['task']],
                lambda t,z:clearance(peer,t,z),lambda *a:speed_ok(peer,*a),air,glue)
            if not review:continue
            proof=check_peers(test,pose,distance)
            if proof['passed']:
                return dict(fleet,paths=test,report=proof,rail_coordination=dict(info,**review))
    return fleet
