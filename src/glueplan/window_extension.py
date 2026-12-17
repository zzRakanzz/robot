"""Bring the preceding stroke into a shared dispensing window."""
from .wait_moves import _overlap
from .insertions import _check_clock
from .fleet_repair import check_peers
import numpy as np


def _clock(path,clock):
    events=[dict(e,start=clock[e['start']],end=clock[e['end']]) for e in path['events']]
    out=dict(path,time_s=[clock[t] for t in path['time_s']],events=events)
    _check_clock(out)
    return out


def _preceding(r,p,j,duration):
    """Use faster free motion after a stroke to delay its approach by as much."""
    events=p['events']
    k=next((i for i in range(j-1,-1,-1) if events[i]['phase']=='glue'),None)
    if not k or events[k-1]['phase'] not in ('air','enter'):return None
    t,q=p['time_s'],p['q7']
    ix={u:i for i,u in enumerate(t)}
    clock={u:u for u in t}
    gain=0.
    for e in reversed(events[k+1:j]):
        if e['phase'] not in ('air','enter','exit','wait'):return None
        if e['phase']=='wait' and e.get('task') is not None:return None
        for i in range(ix[e['end']]-1,ix[e['start']]-1,-1):
            if e['phase']!='wait':
                old=t[i+1]-t[i]
                dt=duration(r,e['tool'],np.asarray(q[i]),np.asarray(q[i+1]),old)
                if not 0<dt<=old:raise ValueError('Invalid motion duration')
                gain+=old-dt
            clock[t[i]]=t[i]+gain
    if gain<.001:return None
    a,b=events[k-1]['start'],events[k]['start']
    for u in t[ix[a]:ix[events[k]['end']]+1]:
        clock[u]=u+gain*min(1.,(u-a)/(b-a))
    return _clock(p,clock),gain


def _earlier(p,j,end):
    """Move a stroke between two free pauses without losing the common end."""
    ev=p['events']
    if j==0 or j+1>=len(ev):return p
    t,q=p['time_s'],p['q7']
    def free(e):
        if e['phase']!='wait' or e.get('task') is not None:return False
        a,b=t.index(e['start']),t.index(e['end'])
        return all(tuple(x)==tuple(q[a]) for x in q[a+1:b+1])
    if not free(ev[j+1]):return p
    i=j
    while i>0 and free(ev[i-1]):i-=1
    if i==j:return p
    delta=min(ev[i]['end']-ev[i]['start']-.05,ev[j]['end']-end-.001)
    if delta<=0:return p
    a,b=ev[i]['end'],ev[j]['end']
    return _clock(p,{u:u-delta if a<=u<=b else u for u in t})


def _first_window(paths,duration):
    """Fit a preceding stroke inside an interval where all its peers dispense."""
    for r,p in paths.items():
        peers=_overlap(v['events'] for k,v in paths.items() if k!=r)
        if not peers:continue
        strokes=[i for i,e in enumerate(p['events']) if e['phase']=='glue']
        for i,j in zip(strokes,strokes[1:]):
            job=p['events'][i]
            end=p['events'][j]['start']
            spans=[(a,b) for a,b in peers if job['end']<=a and b<=end]
            if not spans:continue
            change=_preceding(r,p,j,duration)
            if change is None:continue
            fast,gain=change
            # Overlap is piecewise linear. A maximum occurs at a coincident
            # endpoint or at the largest speed-qualified time shift.
            shifts={gain}
            for a,b in spans:
                for delta in (a-job['start'],b-job['end']):
                    if 0<delta<gain:shifts.add(delta)
            def score(dt):
                return sum(max(0.,min(b,job['end']+dt)-max(a,job['start']+dt)) for a,b in spans)
            dt=max(shifts,key=lambda d:(round(score(d),10),-d))
            if score(dt)<=1e-6:continue
            # Linear interpolation of clocks never shortens an edge below
            # its certified minimum, and leaves all dispensing speeds intact.
            clock={a:a+(b-a)*(dt/gain) for a,b in zip(p['time_s'],fast['time_s'])}
            yield r,_clock(p,clock),dt


def extend_overlap(fleet,duration,pose,distance):
    """Retain only higher concurrency at unchanged makespan after peer review."""
    paths=fleet['paths']
    if len(paths)<2 or fleet.get('pending') or not fleet['report']['passed']:return fleet
    def windows(ps):return _overlap(p['events'] for p in ps.values())
    spans=windows(paths)
    before=sum(b-a for a,b in spans)
    options=[]
    if not spans:
        for r,p,dt in _first_window(paths,duration):
            candidate={**paths,r:p}
            after=sum(b-a for a,b in windows(candidate))
            if after>1e-6:options.append((after,candidate,r,dt))
    for start,end in spans:
        idx={r:next(i for i,e in enumerate(p['events']) if e['phase']=='glue'
                    and e['start']<=start and e['end']>=end) for r,p in paths.items()}
        for r,p in paths.items():
            if p['events'][idx[r]]['start']!=start:continue
            change=_preceding(r,p,idx[r],duration)
            if change is None:continue
            target=next(e['start'] for e in reversed(change[0]['events'][:idx[r]]) if e['phase']=='glue')
            candidate={**paths,r:change[0]}
            for k,v in paths.items():
                if k==r:continue
                candidate[k]=(v if v['events'][idx[k]]['start']<=target else _earlier(v,idx[k],end))
            after=sum(b-a for a,b in windows(candidate))
            if after>before+1e-6:options.append((after,candidate,r,change[1]))
    for after,candidate,r,gain in sorted(options,key=lambda x:-x[0]):
        proof=check_peers(candidate,pose,distance,step=.025)
        if proof['passed']:
            return dict(fleet,paths=candidate,report=proof,window_extension=dict(
                robot=r,transfer_saved_s=gain,before_s=before,after_s=after))
    return fleet


def _single_windows(peers):
    edges = sorted((e[k], n) for events in peers for e in events if e['phase']=='glue'
                   for k,n in [('start',1),('end',-1)])
    last = count = 0
    for t,delta in edges:
        if count==1 and t>last:
            yield last,t
        last=t
        count+=delta


def _interval_proposal(paths, robot, stretch, radius, *, after=None):
    """Maximize overlap with peer openings on a 25 ms delay grid."""
    p=paths[robot]
    events=p['events']
    times=p['time_s']
    if not events or events[0]['phase']!='wait' or events[0].get('task') is not None:
        return None
    if any(e['phase'] not in ('glue','air','exit','enter') for e in events[1:]):
        return None
    if any(tuple(q)!=tuple(p['q7'][0]) for q in p['q7'][:times.index(events[0]['end'])+1]):
        return None
    jobs=[e for e in events if e['phase']=='glue' and (after is None or e['start']>after)]
    if not jobs:
        return None
    peers=[a['events'] for k,a in paths.items() if k!=robot]
    spare=max(q['time_s'][-1] for q in paths.values())-times[-1]
    advance=max(0,min(radius,int((events[0]['end']-.001)*40))) if after is None else 0
    grid=np.arange(-advance,min(radius,int(spare*40))+1)/40
    score=-.0001*np.abs(grid)
    if after is None:
        anchor=events[0]['end']
        previous=None
        windows=_overlap(peers)
    else:
        anchor=previous=max(e['end'] for e in events if e['start']<=after)
        windows=list(_single_windows(peers))
        score[1:]=-np.inf
    traces=[]
    for e in jobs:
        s,t=e['start'],e['end']
        gap=s-previous if previous is not None else 0
        limit=min(int(gap*stretch*40),len(grid)-1)
        if limit<0:
            raise ValueError('Overlapping events')
        choices=np.stack([np.r_[np.full(i,-np.inf),score[:len(grid)-i]]-.0001*i/40
                          for i in range(limit+1)])
        traces.append(choices.argmax(axis=0))
        score=choices.max(axis=0)
        for left,right in windows:
            score+=np.maximum(0,np.minimum(t+grid,right)-np.maximum(s+grid,left))
        previous=t
    index=score.argmax()
    shifts=[]
    for step in reversed(traces):
        shifts.append(float(grid[index]))
        index-=step[index]
    shifts.reverse()
    x=[0,anchor]
    offsets=[0,shifts[0] if after is None else 0]
    for event,delta in zip(jobs,shifts):
        x.extend([event['start'],event['end']])
        offsets.extend([delta,delta])
    clock=dict(zip(times,(np.asarray(times)+np.interp(times,x,offsets)).tolist()))
    changed=_clock(p,clock)
    return {**paths,robot:changed}, tuple(shifts)


def align_intervals(fleet,pose,distance,*,limit=16,margin=.007):
    """Hold makespan fixed while aligning dispensing intervals across arms."""
    from .launch_alignment import overlap
    from .fleet_repair import _sample_peers
    from .fleet_export import execution_summary
    if fleet.get('pending') or len(fleet['paths'])<2 or limit<=0:
        return fleet
    if not fleet['report']['passed']:
        raise ValueError('A verified starting schedule is required')
    paths=fleet['paths']
    history=[]
    for tail,rounds in [(False,6),(True,4)]:
        for _ in range(rounds):
            if limit<=0:break
            shared=_overlap(p['events'] for p in paths.values())
            if tail and not shared:
                break
            gate=shared[-1][-1] if tail else None
            def metric(batch):
                if not tail:
                    return overlap(batch)[0]
                return sum(execution_summary(batch)['execution_metrics']['seconds_by_dispensing_count'][2:])
            baseline=metric(paths)
            pool={}
            for robot in paths:
                for scale in ((.1,.3,.6) if tail else (0,.05,.15,.3,.6)):
                    for radius in ((240,) if tail else (20,80,250)):
                        option=_interval_proposal(paths,robot,scale,radius,after=gate)
                        if option is None:
                            continue
                        candidate,shifts=option
                        gain=metric(candidate)-baseline
                        if gain>(.05 if tail else 1e-5):
                            pool[robot,shifts]=(gain,candidate,scale,radius)
            finish=max(p['time_s'][-1] for p in paths.values())
            for (robot,_),(gain,candidate,scale,radius) in sorted(pool.items(),key=lambda x:-x[1][0]):
                if limit<=0:
                    break
                limit-=1
                if not _sample_peers(candidate,pose,distance,margin,np.arange(0,finish,.15))['passed']:
                    continue
                proof=check_peers(candidate,pose,distance,margin=margin,step=.025)
                if proof['passed'] and proof['makespan_s']<=finish:
                    history.append(dict(robot=robot,scale=scale,radius=radius,after=gate,gain=gain))
                    paths=candidate
                    report=proof
                    break
            else:
                break
    if not history:
        return fleet
    return dict(fleet,paths=paths,report=report,interval_updates=history)


def _release_offsets(paths, robot, earliest, previous):
    """Sweep endpoints of the overlap integral as one arm starts earlier."""
    from .align_glue import intersections
    peers = list(intersections({k:p for k,p in paths.items() if k != robot}))
    slopes = {earliest: 0}
    for a,b in intersections({robot:paths[robot]}):
        for c,d in peers:
            if c >= b or d <= a+earliest:
                continue
            for x,change in ((c-b,1),(c-a,-1),(d-b,-1),(d-a,1)):
                slopes[x] = slopes.get(x,0)+change
    area = slope = 0.
    last = min(slopes)
    for offset,jump in sorted(slopes.items()):
        area += slope*(offset-last)
        if earliest <= offset < -1.e-6 and area > previous+1.e-6:
            yield round(area,9),offset
        slope += jump
        last = offset


def redistribute_launch(fleet, pose, distance, forecast, *, limit, progress):
    """Move idle time behind a productive prefix and keep the suffix reservation."""
    from .air_profile import _available
    from .align_glue import intersections
    from .fleet_export import execution_summary
    from .fleet_repair import _extend_pause, _sample_peers
    from .launch_alignment import _launch_wait, overlap
    from .window_schedule import hold_at_node
    if limit <= 0 or fleet.get('pending') or not fleet['report']['passed'] or len(fleet['paths']) < 2:
        return fleet
    paths = {r:_launch_wait(p) for r,p in fleet['paths'].items()}
    previous = overlap(paths)[0]
    options = []
    for robot,p in paths.items():
        available = _available(p)-.025
        if available <= 0:
            continue
        # Spread the probes over distinct portions of the launch interval.
        proposals = sorted(_release_offsets(paths,robot,-available,previous), reverse=True)
        used = []
        for area,offset in proposals:
            if any(abs(s-offset)<available/(2*limit) for s in used):
                continue
            used.append(offset)
            options.append((area,offset,robot))
            if len(used)==limit:
                break
    for trial,(area,offset,r) in enumerate(sorted(options,reverse=True)[:limit],1):
        p = _extend_pause(paths[r],0,offset)
        shifted = {**paths,r:p}
        windows = list(intersections(shifted))
        end = p['time_s'][-1]
        probe = _sample_peers(shifted,pose,distance,.007,
                              np.arange(p['time_s'][1],end,.1))
        if probe['passed']:
            probe = check_peers(shifted,pose,distance,step=.005)
        if probe['passed']:
            choices = [(area,0.,None,shifted)]
        else:
            contact = probe['time_s']
            shared_end = max((b for a,b in windows if b < contact),default=None)
            if shared_end is None or r not in probe['pair']:
                continue
            # After this stop the original local times apply again.
            dry = [(e['start'],e['end']) for e in p['events']
                   if e['phase'] in ('air','exit','enter') and e['end'] >= shared_end and e['start'] < contact]
            knots = [i for i,t in enumerate(p['time_s']) if shared_end <= t < contact
                     and 0<i<len(p['time_s'])-1 and any(a<=t<=b for a,b in dry)]
            choices = []
            for j in np.linspace(0,len(knots)-1,min(5,len(knots)),dtype=int):
                i = knots[j]
                test = {**paths,r:hold_at_node(p,i,-offset)}
                shared = overlap(test)[0]
                if shared <= previous+1.e-6:
                    continue
                risk = forecast(test,probe['pair'],contact) if forecast else None
                choices.append((shared,float(risk) if risk is not None else 1.,i,test))
        for shared,_,i,test in sorted(choices,key=lambda x:(-x[0],x[1])):
            if i is None:
                report = probe
            else:
                t = p['time_s'][i]
                if not _sample_peers(test,pose,distance,.007,np.arange(t,t-offset,.1))['passed']:
                    continue
                report = check_peers(test,pose,distance,step=.005)
                if not report['passed']:
                    continue
            if report['makespan_s']>fleet['report']['makespan_s']+1.e-7:
                continue
            change = dict(robot=r,early_s=-offset,hold_start_s=p['time_s'][i] if i is not None else None,
                          hold_s=-offset if i is not None else 0.,previous_full_s=previous,full_s=shared,
                          conflict_pair=probe.get('pair'),conflict_s=None if probe['passed'] else float(probe['time_s']),trial=trial)
            progress(dict(stage='fleet_release_window',robot_id=r,message='起步与关胶等待重新分配，已复核共同时间表',**change))
            return dict(fleet,paths=test,report=report,release_window=change,**execution_summary(test))
    return fleet
