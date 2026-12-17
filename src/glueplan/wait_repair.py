"""Reduce the last finish time by jointly moving stationary reservations."""
from itertools import product
import numpy as np
from .insertions import _check_clock
from .fleet_repair import _extend_pause, _sample_peers, check_peers


def witness_times(path, index, observed_shift, sample, shifts):
    """Times at which each shifted clock repeats an observed pose."""
    if index is None:
        return sample,sample
    e=path['events'][index]
    if sample<e['start']:
        return sample,sample
    if sample<=e['end']+observed_shift:
        return e['start'],e['end']+shifts
    if sample>=path['time_s'][-1]+observed_shift:
        return path['time_s'][-1]+shifts,np.inf
    when=sample+(shifts-observed_shift)
    return when,when


def repair_waits(paths, indices, pose, distance, *, tick=5., max_delay=60.,
                 limit=200, margin=.007, progress=None, forecast=None):
    """For a qualified schedule change one pause per selected robot.

    Each conflict eliminates a pair of pause choices, independent of third
    parties. Coarse samples only reject. Return after full common-clock review.
    """
    if not (tick>0 and max_delay>=0 and limit>0 and margin>=0):
        raise ValueError('Invalid time search parameters')
    robots=list(paths)
    end=max(p['time_s'][-1] for p in paths.values())
    options={}
    for r,p in paths.items():
        offsets={0.}
        if r in indices:
            e=p['events'][indices[r]]
            _extend_pause(p,indices[r],0.)
            low=min(0.,e['start']+.03-e['end'])
            high=min(max_delay,end-p['time_s'][-1])
            offsets.update(map(float,np.arange(low,high,tick)))
        options[r]=sorted(offsets)
    finish=np.array([paths[r]['time_s'][-1] for r in robots])
    # Enumerate only when the number of combinations is bounded.
    from math import prod
    if prod(map(len,options.values()))>500000:
        raise ValueError('Reduce time resolution or optimize a smaller robot group')
    if not indices:return None
    choices=np.asarray(list(product(*(options[r] for r in robots))))
    spans=(finish+choices).max(axis=1)
    active=spans<end-1e-7
    witnesses={}
    ranking=np.lexsort((np.abs(choices).sum(axis=1),choices.sum(axis=1),spans))
    tried=0
    shifts={}
    while tried<limit:
        live=ranking[active[ranking]]
        if not len(live):
            break
        def materialize(k):
            test=dict(paths)
            for i,r in enumerate(robots):
                d=float(choices[k,i])
                if d:
                    if (r,d) not in shifts:
                        shifts[r,d]=_extend_pause(paths[r],indices[r],d)
                    test[r]=shifts[r,d]
            return test
        k=live[0]
        if forecast is not None and witnesses:
            pair=next(reversed(witnesses))
            t=witnesses[pair][-1]
            def priority(i):
                score=forecast(materialize(i),pair,t)
                return (float(score) if score is not None else 1.,choices[i].sum())
            k=min([i for i in live[:6] if spans[i]==spans[k]],key=priority)
        test=materialize(k)
        delta=dict(zip(robots,choices[k].tolist()))
        tried+=1
        for pair in reversed(witnesses):
            a,b=pair
            proof=_sample_peers({a:test[a],b:test[b]},pose,distance,margin,witnesses[pair][-20:])
            if not proof['passed']:
                break
        else:
            start=min(min(paths[r]['events'][indices[r]]['end'],test[r]['events'][indices[r]]['end'])
                      for r in indices if delta[r])
            proof=_sample_peers(test,pose,distance,margin,np.arange(start,spans[k],.25))
            if proof['passed']:
                proof=check_peers(test,pose,distance,margin=margin)
        if progress:
            progress(dict(trial=tried,delta=delta,remaining=len(live),**proof))
        if proof['passed']:
            return dict(paths=test,report=proof,delta=delta,tried=tried)
        pair=tuple(proof['pair'])
        witnesses.setdefault(pair,[]).append(proof['time_s'])
        # Simultaneous recurrence of the exact two poses proves the same
        # conflict. Do not exclude neighbouring offsets on distance alone.
        windows=[witness_times(paths[r],indices.get(r),delta[r],proof['time_s'],
                               choices[:,robots.index(r)]) for r in pair]
        (a,b),(c,d)=windows
        active&=(b<c)|(d<a)
        active[k]=False
    return None


def compress_critical(paths, arms, rail_speed, joint_speeds, tcp_speed,
                      speed_ok, pose, distance, *, after=0.):
    """Keep geometry unchanged and shorten only qualified critical-arm air edges."""
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    _check_clock(p)
    limits=np.r_[rail_speed,joint_speeds]
    if not np.isfinite(limits).all() or min(limits)<=0 or not np.isfinite(tcp_speed) or tcp_speed<=0:
        raise ValueError('Invalid speed limits')
    times=p['time_s']
    index={t:i for i,t in enumerate(times)}
    cuts={}
    for e in p['events']:
        if e['phase'] not in ('air','exit') or e['end']<=after:
            continue
        t=e['tool']
        arm=arms[r,t]
        for i in range(index[e['start']],index[e['end']]):
            dt=times[i+1]-times[i]
            if times[i]<after or dt<.08:
                continue
            x,y=p['q7'][i:i+2]
            v=np.subtract(y,x)
            peak=max(np.linalg.norm(arm.point_and_jacobian(x+u*v)[2]@v)
                     for u in np.linspace(0.,1.,13))
            d=1.025*max(.02,np.max(abs(v)/limits),peak/tcp_speed)
            while d<dt-.001:
                if speed_ok(r,t,x,y,float(d),tcp_speed):
                    cuts[i]=float(dt-d)
                    break
                d*=1.065
    while cuts:
        shifted=[]
        saved=0.
        for j,old in enumerate(times):
            shifted.append(old-saved)
            saved+=cuts.get(j,0.)
        events=[dict(e,start=shifted[index[e['start']]],end=shifted[index[e['end']]]) for e in p['events']]
        candidate=dict(paths)
        candidate[r]=dict(p,time_s=shifted,events=events)
        proof=check_peers(candidate,pose,distance)
        if proof['passed']:
            return dict(paths=candidate,report=proof,robot=r,cuts=list(cuts.items()))
        # Keep the original clock through the conflict and retry only later edges.
        remaining={j:d for j,d in cuts.items() if times[j]>proof['time_s']}
        if len(remaining)==len(cuts):
            return None
        cuts=remaining
    return None


def optimize_reservations(fleet, arms, rail_speed, joint_speeds, tcp_speed,
                          speed_ok, pose, distance, forecast=None):
    """Work after the last simultaneous process interval and preserve its duration."""
    paths=fleet['paths']
    if not fleet['report']['passed']:
        raise ValueError('Expected a reviewed input fleet')
    changes={}
    for p in paths.values():
        for e in p['events']:
            if e['phase']=='glue':
                for key,delta in (('start',1),('end',-1)):
                    changes[e[key]]=changes.get(e[key],0)+delta
    count=0
    protected=0.
    for t in sorted(changes):
        if count==len(paths):
            protected=t
        count+=changes[t]
    idx={}
    for r,p in paths.items():
        for i,e in enumerate(p['events']):
            if e['phase']=='wait' and e['start']>=protected:
                idx[r]=i
    last=max(paths,key=lambda r:paths[r]['time_s'][-1])
    meta=dict(protected_until_s=protected,wait_delta_s={},changed_edges=0)
    report=fleet['report']
    if last in idx:
        # Bound group size independently of station robot count.
        group=sorted(idx,key=lambda k:-paths[k]['time_s'][-1])[:4]
        selected={r:idx[r] for r in group}
        tick=5.
        while np.prod([2+(50.+paths[r]['events'][i]['end']-paths[r]['events'][i]['start'])/tick
                       for r,i in selected.items()])>450000:
            tick*=2
        ret=repair_waits(paths,selected,pose,distance,tick=tick,max_delay=50.,limit=650,forecast=forecast)
        if ret:
            paths,report=ret['paths'],ret['report']
            meta.update(wait_delta_s=ret['delta'],tried=ret['tried'])
    last=max(paths,key=lambda r:paths[r]['time_s'][-1])
    gate=paths[last]['events'][idx[last]]['end'] if last in idx else protected
    result=compress_critical(paths,arms,rail_speed,joint_speeds,tcp_speed,speed_ok,
                             pose,distance,after=gate)
    if result:
        paths,report=result['paths'],result['report']
        meta.update(robot=last,changed_edges=len(result['cuts']),cuts=result['cuts'])
    meta['saved_s']=float(fleet['report']['makespan_s']-report['makespan_s'])
    return dict(fleet,paths=paths,report=report,reservation_repair=meta)


def release_after_overlap(fleet, pose, distance, *, forecast, limit, progress=None):
    """Advance support and return trips without moving the last shared stroke.

    Change one free, single-edge hold per arm. Other robots keep their clocks
    while that arm is tested. Conflict observations order later probes and the
    temporal model ranks nearby departure choices, never certifies clearance.
    """
    from .align_glue import intersections
    from .fleet_export import execution_summary
    from .fleet_repair import _grid
    if not limit or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    paths=fleet['paths']
    protected=max((end for _,end in intersections(paths)),default=0.)
    if not protected:
        return fleet
    changes=[]
    for robot in sorted(paths,key=lambda r:-paths[r]['time_s'][-1]):
        path=paths[robot]
        times=path['time_s']
        holds=[(e['end']-e['start'],i) for i,e in enumerate(path['events'][:-1])
               if e['phase']=='wait' and e.get('task') is None and e['start']>=protected
               and times.index(e['end'])==times.index(e['start'])+1]
        if not holds:
            continue
        duration,index=max(holds)
        witnesses=[]
        best=0.
        chosen=None
        attempts=0
        def candidate(gain):
            return {**paths,robot:_extend_pause(path,index,-gain)}
        def score(gain):
            pair,when,old=witnesses[-1]
            value=forecast(candidate(gain),pair,max(0.,when+old-gain))
            return (1. if value is None else float(value),-gain)
        # The coarse pass samples disconnected feasible intervals. Refine
        # locally from the best verified finish, keeping the original option.
        step=max(.05,duration/10.)
        upper=duration-.03
        while attempts<limit and upper-best>.009:
            remaining=[float(x) for x in np.arange(upper,best+.001,-step)]
            while remaining and attempts<limit:
                gain=min(remaining[:3],key=score) if forecast and witnesses else remaining[0]
                remaining.remove(gain)
                test=candidate(gain)
                attempts+=1
                start=path['events'][index]['end']-gain
                for pair,when,old in reversed(witnesses[-8:]):
                    probe=_sample_peers({r:test[r] for r in pair},pose,distance,.007,
                                        [when,max(start,when+old-gain)])
                    if not probe['passed']:
                        break
                else:
                    probe=_sample_peers(test,pose,distance,.007,np.arange(start,times[-1],.2))
                    if probe['passed']:
                        grid=(x for x in _grid(test,.005) if start<=x<=times[-1])
                        probe=_sample_peers(test,pose,distance,.007,grid,dense=True)
                if not probe['passed']:
                    witnesses.append((probe['pair'],probe['time_s'],gain))
                    continue
                best=gain
                chosen=test
                remaining=[x for x in remaining if x>best]
            upper=min(upper,best+step*.99)
            step/=5.
            if step<.009:
                break
        if chosen is not None:
            paths=chosen
            changes.append(dict(robot=robot,wait_start_s=path['events'][index]['start'],
                                released_s=best,trials=attempts))
            if progress:
                progress(dict(stage='fleet_release',robot_id=robot,released_s=best,
                              message=f'{robot} 保持共同开胶区间，提前 {best:.3f} 秒出发'))
    if not changes:
        return fleet
    proof=check_peers(paths,pose,distance,step=.005)
    if not proof['passed']:
        return fleet
    return dict(fleet,paths=paths,report=proof,released_holds=changes,**execution_summary(paths))
