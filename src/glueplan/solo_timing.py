"""Shorten air moves during which all other arms remain stationary."""
from bisect import bisect_right
from math import isfinite
from .insertions import _check_clock
import numpy as np


def compress_fleet(fleet, arms, rail_speed, joint_speeds, tcp_speed,
                   speed_ok, pose, distance):
    """Refine a reviewed simulation clock. Retain it if the new check fails."""
    from .fleet_repair import check_peers
    if not fleet['report']['passed']:
        raise ValueError('Review the input fleet before compression')
    duration=air_duration(arms,rail_speed,joint_speeds,tcp_speed,speed_ok)
    update=retime_solo(fleet['paths'],duration)
    if not update['changed_edges']:
        return fleet
    paths=update.pop('paths')
    report=check_peers(paths,pose,distance)
    if not report['passed']:
        return dict(fleet,compression_rejected=report)
    return dict(fleet,paths=paths,report=report,compression=update)


def retime_final_excursion(paths,robot,qualified_duration,pose,distance):
    """Re-time only the last trip of a bottleneck arm, then check every pair."""
    from .fleet_repair import check_peers
    from .window_schedule import _slice,_join
    p=paths[robot]
    t=p['time_s']
    if any(other['time_s'][-1]>=t[-1] for r,other in paths.items() if r!=robot):
        return None
    q=p['q7']
    if tuple(q[0])!=tuple(q[-1]):
        return None
    departures={e['start'] for e in p['events'] if e['phase'] in ('air','enter')}
    start=next((t[i] for i in range(len(t)-2,-1,-1)
                if t[i] in departures and tuple(q[i])==tuple(q[0])),None)
    if start is None or any(e['start']>=start and e['phase'] in ('hold','wait') for e in p['events']):
        return None
    update=retime_solo({robot:_slice(p,start,t[-1])},qualified_duration)
    if not update['changed_edges']:
        return None
    tail=update['paths'][robot]
    candidate=dict(paths)
    candidate[robot]=_join([_slice(p,0.,start),tail]) if start else tail
    report=check_peers(candidate,pose,distance,step=.025)
    if not report['passed']:
        return None
    return dict(paths=candidate,report=report,after=start,edges=update['changed_edges'],
                saved_s=t[-1]-report['makespan_s'])


def air_duration(arms,rail_speed,joint_speeds,tcp_speed,speed_ok,*,min_edge_s=.08):
    """Build a speed-qualified proposal for a fixed joint-space edge."""
    limits=np.r_[rail_speed,joint_speeds]
    if (not np.isfinite(limits).all() or min(limits)<=0 or not isfinite(tcp_speed)
            or tcp_speed<=0 or not isfinite(min_edge_s) or min_edge_s<=0):
        raise ValueError('Invalid station speed limits')
    def duration(r,t,x,y,original):
        if original<min_edge_s:
            return original
        arm=arms[r,t]
        v=np.asarray(y)-x
        # The Jacobian gives a proposal only. Bound the full edge before accepting.
        peak=max(np.linalg.norm(arm.point_and_jacobian(x+u*v)[2]@v)
                 for u in np.linspace(0.,1.,13))
        proposed=max(min(.02,min_edge_s),1.04*max(np.max(np.abs(v)/limits),peak/tcp_speed))
        while proposed<original-.001:
            if speed_ok(r,t,x,y,proposed,tcp_speed):
                return float(proposed)
            proposed*=1.08
        return original
    return duration


def compress_before_overlap(fleet,qualified_duration,pose,distance,*,align_prefix=False):
    """Advance the first common dispense window by the same time on every arm."""
    from .wait_moves import _overlap
    from .fleet_repair import check_peers,_sample_peers
    paths=fleet['paths']
    if fleet.get('pending') or not fleet['report']['passed'] or len(paths)<2:return fleet
    windows=_overlap(p['events'] for p in paths.values())
    if not windows:return fleet
    gate=windows[0][0]
    air={}
    pauses={}
    terminal={}
    for r,p in paths.items():
        t,q=p['time_s'],p['q7']
        ix={u:i for i,u in enumerate(t)}
        available=air[r]={}
        idle=pauses[r]={}
        terminal[r]=0.
        for e in p['events']:
            if e['end']>gate:break
            a,b=ix[e['start']],ix[e['end']]
            if e['phase']=='glue':
                terminal[r]=0.
            elif e['phase']=='wait' and e.get('task') is None and b==a+1 and tuple(q[a])==tuple(q[b]):
                idle[a]=max(0.,t[b]-t[a]-(.005 if align_prefix else .05))
                terminal[r]=max(terminal[r],idle[a])
            elif e['phase'] in ('air','enter','exit'):
                for i in range(a,b):
                    old=t[i+1]-t[i]
                    dt=qualified_duration(r,e['tool'],np.asarray(q[i]),np.asarray(q[i+1]),old)
                    if not 0<dt<=old:raise ValueError('Invalid motion duration')
                    if dt<old-1e-7:available[i]=old-dt
    room={r:sum(v.values()) for r,v in air.items()}
    positive=[d for d in room.values() if d>0]
    if not positive:return fleet
    base=min(positive)
    capacity=min(room[r]+sum(pauses[r].values()) for r in paths)
    cap=capacity if align_prefix else min(max(positive),capacity)
    # Prefer a local wait immediately before the common interval. A long
    # earlier wait can absorb the part normally saved by faster free motion.
    target=min(cap,base+min((terminal[r] for r in paths if room[r]<=base),default=0.))
    rejected=[]
    trials=(cap,.95*cap,.8*cap,.5*cap) if align_prefix else (target,min(cap,base),target*.5)
    for delta in dict.fromkeys(trials):
        if delta<.001:continue
        candidate={}
        changes={}
        for r,p in paths.items():
            cuts={}
            left=delta
            def take(i,amount):
                nonlocal left
                if left>0 and amount>0:
                    cuts[i]=cuts.get(i,0.)+min(left,amount)
                    left=max(0.,left-amount)
            waits=pauses[r]
            if align_prefix:
                for i,v in waits.items():take(i,v)
            for i,v in air[r].items():take(i,v)
            if not room[r] and waits:
                i=max(waits,key=waits.get)
                take(i,min(base,waits[i]))
            for i in reversed(waits):take(i,waits[i]-cuts.get(i,0.))
            if left>1e-7:raise ValueError('Insufficient idle time')
            clock={}
            saved=0.
            for i,t in enumerate(p['time_s']):
                clock[t]=t-saved
                saved+=cuts.get(i,0.)
            candidate[r]=dict(p,time_s=list(clock.values()),events=[
                dict(e,start=clock[e['start']],end=clock[e['end']]) for e in p['events']])
            _check_clock(candidate[r])
            changes[r]=dict(air_s=sum(x for i,x in cuts.items() if i in air[r]),edges=len(cuts))
        proof=_sample_peers(candidate,pose,distance,.007,[*rejected,*np.arange(0.,gate,.2)])
        if proof['passed']:proof=check_peers(candidate,pose,distance,step=.025)
        if proof['passed']:
            key='prefix_advance' if align_prefix else 'common_advance'
            return dict(fleet,paths=candidate,report=proof,**{key:dict(
                window_s=gate,saved_s=delta,changes=changes)})
        rejected.append(proof['time_s'])
    return fleet


def compress_free_motion(fleet,qualified_duration,pose,distance):
    """Shorten dry edges on every chain after the last shared dispense window."""
    from .wait_moves import _overlap
    from .fleet_repair import check_peers
    from .window_extension import _clock
    paths=fleet['paths']
    if fleet.get('pending') or not fleet['report']['passed'] or len(paths)<2:
        return fleet
    windows=_overlap(p['events'] for p in paths.values())
    gate=windows[-1][1] if windows else 0.
    end=max(p['time_s'][-1] for p in paths.values())
    savings={}
    for r,p in paths.items():
        t=p['time_s']
        q=np.asarray(p['q7'])
        ix={u:i for i,u in enumerate(t)}
        cuts=np.zeros(len(t))
        for e in p['events']:
            if e['start']<gate or e['phase'] not in ('air','enter','exit'):
                continue
            for i in range(ix[e['start']],ix[e['end']]):
                old=t[i+1]-t[i]
                dt=qualified_duration(r,e['tool'],q[i],q[i+1],old)
                if not 0<dt<=old:
                    raise ValueError('Invalid dry motion duration')
                if old-dt>1e-6:
                    cuts[i+1]=old-dt
        savings[r]=cuts.cumsum()
    if max(paths[r]['time_s'][-1]-s[-1] for r,s in savings.items())>=end-1e-6:
        return fleet
    # If a new conflict appears, retain the original reservation through
    # the next event of each affected arm and try only later savings.
    for _ in range(len(paths)+1):
        trial={}
        for r,p in paths.items():
            t=p['time_s']
            trial[r]=_clock(p,dict(zip(t,(np.asarray(t)-savings[r]).tolist())))
        if max(p['time_s'][-1] for p in trial.values())>=end-1e-6:
            break
        proof=check_peers(trial,pose,distance,step=.025)
        if proof['passed']:
            return dict(fleet,paths=trial,report=proof,free_motion=dict(
                after_s=gate,saved_s=end-proof['makespan_s'],
                by_robot_s={r:float(s[-1]) for r,s in savings.items()},
                changed_edges=sum(int(np.count_nonzero(np.diff(s))) for s in savings.values())))
        changed=False
        for r in proof['pair']:
            p=trial[r]
            stop=next((e['end'] for e in p['events'] if e['end']>=proof['time_s']),p['time_s'][-1])
            lost=savings[r][p['time_s'].index(stop)]
            if lost>0:
                savings[r]=np.maximum(0.,savings[r]-lost)
                changed=True
        if not changed:break
    return fleet


def compress_tail(fleet,qualified_duration,pose,distance):
    """Re-time collinear dry subsegments after the last all-arm dispense."""
    from .wait_moves import _overlap
    from .fleet_repair import check_peers
    paths=fleet['paths']
    if len(paths)<2 or fleet.get('pending') or not fleet['report']['passed']:return fleet
    windows=_overlap(p['events'] for p in paths.values())
    if not windows:return fleet
    gate=windows[-1][1]
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    _check_clock(p)
    t,q=p['time_s'],p['q7']
    if any(a['time_s'][-1]>=t[-1] for k,a in paths.items() if k!=r):return fleet
    ix={u:i for i,u in enumerate(t)}
    cuts={}
    for e in p['events']:
        if e['start']<gate or e['phase'] not in ('air','enter','exit'):continue
        for i in range(ix[e['start']],ix[e['end']]):
            dt=t[i+1]-t[i]
            if dt<.5:continue
            n=min(8,int(dt/.25))
            z=np.linspace(q[i],q[i+1],n+1)
            durations=[qualified_duration(r,e['tool'],x,y,dt/n) for x,y in zip(z,z[1:])]
            if not all(0<d<=dt/n for d in durations):raise ValueError('Invalid subsegment duration')
            if sum(durations)<dt-.001:cuts[i]=(z[1:].tolist(),durations)
    if not cuts:return fleet
    # Unchanged edges retain their exact displacement and duration. A smaller
    # advance only lengthens previously qualified subsegments.
    for fraction in (1.,.5,.25):
        times=[t[0]]
        nodes=[q[0]]
        clock={t[0]:t[0]}
        saved=0.
        for i in range(len(t)-1):
            if i in cuts:
                points,dt=cuts[i]
                uniform=(t[i+1]-t[i])/len(dt)
                for point,d in zip(points,dt):
                    saved+=fraction*(uniform-d)
                    times.append(times[-1]+uniform-fraction*(uniform-d))
                    nodes.append(point)
            else:
                nodes.append(q[i+1])
                times.append(t[i+1]-saved)
            times[-1]=clock[t[i+1]]=t[i+1]-saved
        events=[dict(e,start=clock[e['start']],end=clock[e['end']]) for e in p['events']]
        candidate={**paths,r:dict(p,time_s=times,q7=nodes,events=events)}
        report=check_peers(candidate,pose,distance,step=.025)
        if report['passed'] and report['makespan_s']<t[-1]:
            return dict(fleet,paths=candidate,report=report,tail_timing=dict(
                robot=r,after_s=gate,edges=len(cuts),fraction=fraction,saved_s=t[-1]-report['makespan_s']))
    return fleet


def compress_return(fleet,qualified_duration,pose,distance):
    """Keep all process timestamps fixed, including those on the last arm."""
    from .fleet_repair import check_peers
    paths=fleet['paths']
    if not paths or not fleet['report']['passed']:
        return fleet
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    finish=p['time_s'][-1]
    if any(v['time_s'][-1]>=finish for k,v in paths.items() if k!=r):
        return fleet
    last=max((e['end'] for e in p['events'] if e['phase']=='glue'),default=None)
    if last is None or last>=finish or tuple(p['q7'][0])!=tuple(p['q7'][-1]):
        return fleet
    update=retime_solo({r:p},qualified_duration,after=last)
    if not update['changed_edges']:
        return fleet
    candidate={**paths,**update['paths']}
    report=check_peers(candidate,pose,distance,step=.025)
    if not report['passed'] or report['makespan_s']>=finish:
        return fleet
    return dict(fleet,paths=candidate,report=report,return_timing=dict(
        robot=r,after_s=last,edges=update['changed_edges'],saved_s=finish-report['makespan_s']))


def retime_solo(paths, qualified_duration, *, after=0.):
    """Preserve every pose and dispensing interval, and shorten concurrent waits.

    qualified_duration(robot, tool, q0, q1, original_seconds) must return
    a speed-checked duration. The output still needs a full peer review.
    """
    moving=[]
    for r,p in paths.items():
        _check_clock(p)
        for e in p['events']:
            if e['phase'] in ('hold','wait'):
                i,j=(p['time_s'].index(e[k]) for k in ('start','end'))
                if any(tuple(q)!=tuple(p['q7'][i]) for q in p['q7'][i+1:j+1]):
                    raise ValueError('Moving hold')
            else:
                moving.append((r,e))
    cuts=[]
    for r,e in moving:
        if e['start']<after or e['phase'] not in ('air','exit'):
            continue
        p=paths[r]
        t=p['time_s']
        q=p['q7']
        i,j=(t.index(e[k]) for k in ('start','end'))
        blockers=[(v['start'],v['end'])for k,v in moving if k!=r and
                  v['start']<e['end'] and v['end']>e['start']]
        for k in range(i,j):
            a,b=t[k:k+2]
            if any(l<b and h>a for l,h in blockers):
                continue
            dt=float(qualified_duration(r,e['tool'],q[k],q[k+1],b-a))
            if not isfinite(dt) or dt<=0 or dt>b-a:
                raise ValueError('Invalid motion duration')
            if dt<b-a-1.e-9:
                cuts.append((a,b,b-a-dt))
    cuts.sort()
    starts=[]
    saved=[0.]
    for a,b,d in cuts:
        starts.append(a)
        saved.append(saved[-1]+d)
    def clock(t):
        j=bisect_right(starts,t)
        if not j:
            return t
        a,b,d=cuts[j-1]
        if t>=b:
            return t-saved[j]
        return t-saved[j-1]-d*((t-a)/(b-a))
    out={}
    for r,p in paths.items():
        v=dict(p,time_s=[clock(t) for t in p['time_s']],
               events=[dict(e,start=clock(e['start']),end=clock(e['end'])) for e in p['events']])
        _check_clock(v)
        out[r]=v
    return dict(paths=out,saved_s=saved[-1],changed_edges=len(cuts),cuts=cuts)
