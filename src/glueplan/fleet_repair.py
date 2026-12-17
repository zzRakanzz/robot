"""Recover current-run excursions against synchronized peer trajectories."""
from bisect import bisect_right
from itertools import combinations, islice
from math import ceil, isfinite
import numpy as np
from .insertions import insert_trip, _check_clock, unassigned_park


def _grid(paths, step):
    times = sorted({t for p in paths.values() for t in p['time_s']})
    yield times[0]
    for a,b in zip(times,times[1:]):
        n = max(1,ceil((b-a)/step))
        for j in range(1,n):
            yield a+(b-a)*(j/n)
        yield b


def shorten_return(paths, robot, task, pose, distance, *, step=.05):
    """Join adjacent dry moves at an identical posture. Recheck the shifted clock."""
    path=paths[robot]
    ts,q,events=path['time_s'],path['q7'],path['events']
    cuts=[]
    for left,right in zip(events,events[1:]):
        if (left['phase']!='exit' or right['phase'] not in ('air','enter')
                or task not in (left.get('task'),right.get('task'))):
            continue
        mid=ts.index(left['end'])
        after={tuple(q[j]):j for j in range(mid+1,ts.index(right['end']))}
        for i in range(ts.index(left['start'])+1,mid):
            j=after.get(tuple(q[i]))
            if j is not None:
                cuts.append((ts[j]-ts[i],i,j))
    for saved,i,j in sorted(cuts,reverse=True):
        def shift(t):
            return t if t<=ts[i] else ts[i] if t<=ts[j] else t-saved
        changed=dict(time_s=ts[:i+1]+[shift(t) for t in ts[j+1:]],
                     q7=q[:i+1]+q[j+1:],events=[
                     dict(e,start=shift(e['start']),end=shift(e['end'])) for e in events])
        _check_clock(changed)
        candidate={**paths,robot:changed}
        report=check_peers(candidate,pose,distance,step=step)
        if report['passed']:
            return dict(paths=candidate,report=report,saved_s=saved)
    return None


def check_peers(paths, pose, distance, *, margin=.007, step=.05):
    """Sample every command knot and intermediate times. Hold completed arms.

    pose(robot, q) must use the complete mounted assembly. distance(a,b)
    returns a lower bound in metres. Stops at the first failing sample.
    """
    if not paths or not 0<step<=.05 or not isfinite(margin) or margin<0:
        raise ValueError('Invalid fleet or sampling parameters')
    for p in paths.values():
        _check_clock(p)
        if not np.isfinite(p['q7']).all():
            raise ValueError('Nonfinite coordinates')
    return _sample_peers(paths,pose,distance,margin,_grid(paths,step),dense=True)


def _dense_positions(paths, grid):
    """Interpolate the original joint clock in bounded blocks, including holds."""
    arrays = [(np.asarray(p['time_s'],float),np.asarray(p['q7'],float))
              for p in paths.values()]
    stream = iter(grid)
    while block := list(islice(stream,512)):
        times = np.asarray(block,float)
        positions = []
        for knots,q in arrays:
            j = knots.searchsorted(times,side='right')
            x = q[j-1]
            # The common verification grid is chronological. After the last
            # command this arm remains stationary, even while peers move.
            n = int(np.count_nonzero(j<len(knots)))
            if n:
                k = j[:n]
                alpha = (times[:n]-knots[k-1])/(knots[k]-knots[k-1])
                x[:n] += (q[k]-x[:n])*alpha[:,None]
            positions.append(x)
        yield from zip(block,zip(*positions))


def _probe_positions(paths,grid):
    """Small conflict probes can be unordered and touch just a few knots."""
    for t in grid:
        positions = []
        for p in paths.values():
            times,q = p['time_s'],p['q7']
            j = bisect_right(times,t)
            x = np.asarray(q[j-1],float)
            if j<len(times):
                x = x+(q[j]-x)*((t-times[j-1])/(times[j]-times[j-1]))
            positions.append(x)
        yield t,positions


def _sample_peers(paths,pose,distance,margin,grid,*,dense=False):
    checks = {pair:dict(pair=pair,count=0,minimum_m=float('inf'))
              for pair in combinations(paths,2)}
    previous = {}
    poses = {}
    samples = _dense_positions if dense else _probe_positions
    for t,positions in samples(paths,grid):
        for r,x in zip(paths,positions):
            key = tuple(x)
            if previous.get(r)!=key:
                poses[r] = pose(r,x)
                previous[r] = key
        for (a,b),item in checks.items():
            if t>max(paths[a]['time_s'][-1],paths[b]['time_s'][-1]):
                continue
            gap = float(distance(poses[a],poses[b]))
            if not isfinite(gap):
                raise ValueError('Missing pair distance')
            item['count'] += 1
            if gap<item['minimum_m']:
                item['minimum_m']=gap
                item['minimum_at_s']=float(t)
            if gap<margin:
                return dict(passed=False,pair=(a,b),time_s=t,gap_m=gap)
    return dict(passed=True,checks=list(checks.values()),makespan_s=t)


def _extend_pause(path,index,extra):
    evt=path['events'][index]
    if evt['phase'] not in ('wait','hold'):
        raise ValueError('Expected a stationary pause')
    t,q=path['time_s'],path['q7']
    a,b=t.index(evt['start']),t.index(evt['end'])
    if any(tuple(v)!=tuple(q[a]) for v in q[a:b+1]):
        raise ValueError('Moving hold')
    start=evt['end']
    def shifted(x):
        return x+extra if x>=start else x
    return dict(time_s=[shifted(x) for x in t],q7=q,
                events=[dict(e,start=shifted(e['start']),end=shifted(e['end']))
                        for e in path['events']])


def _continuous_waits(path, waits):
    """Treat consecutive free holds at the same pose as one available interval."""
    selected=set(waits)
    if len(selected)<2:
        return path,waits
    events=[]
    ids=[]
    for j,e in enumerate(path['events']):
        if j in selected:
            if (j-1 in selected and e['phase']=='wait' and e.get('task') is None and
                    events[-1]['end']==e['start'] and
                    dict(events[-1],start=e['start'],end=e['end'])==e):
                a=path['time_s'].index(events[-1]['start'])
                b=path['time_s'].index(e['end'])
                if any(tuple(q)!=tuple(path['q7'][a]) for q in path['q7'][a+1:b+1]):
                    raise ValueError('Wait contains motion')
                events[-1]=dict(events[-1],end=e['end'])
                continue
            ids.append(len(events))
        events.append(e)
    if not selected.issubset(range(len(path['events']))):
        raise ValueError('Unknown wait')
    return dict(path,events=events),ids


def _terminal_slot(paths, robot, trip, pose, distance, margin, step, shift_step, *,
                   extend=False):
    """Search free slack first. On recovery, search until all peers have stopped."""
    from .window_schedule import _join
    chain=paths[robot]
    if (chain['events'][-1]['phase'] not in ('exit','air') or
            tuple(chain['q7'][-1])!=tuple(trip['q7'][0]) or
            tuple(trip['q7'][0])!=tuple(trip['q7'][-1])):
        return None
    start=chain['time_s'][-1]
    slack=max(p['time_s'][-1] for p in paths.values())-start-trip['time_s'][-1]
    if slack<0 and not extend:
        return None
    # After the last peer stops, further delays repeat the same geometry.
    lower=max(0.,slack) if extend else 0.
    upper=max(p['time_s'][-1] for p in paths.values())-start if extend else slack
    witnesses=[]
    for index in range(int(extend and slack>=0),ceil((upper-lower)/shift_step)+1):
        delay=min(lower+index*shift_step,upper)
        parts=[chain]
        if delay:
            parts.append(dict(q7=[trip['q7'][0]]*2,time_s=[0.,delay],
                events=[dict(phase='wait',task=None,tool=trip['events'][0].get('tool'),start=0.,end=delay)]))
        candidate=dict(paths)
        candidate[robot]=_join([*parts,trip])
        end=candidate[robot]['time_s'][-1]
        probes=[t for t in witnesses[-8:] if start<=t<=end]
        probes.extend(np.arange(start+delay,end,.25))
        for peer in paths:
            if robot==peer:continue
            review=_sample_peers({robot:candidate[robot],peer:paths[peer]},pose,distance,margin,probes)
            if not review['passed']:
                witnesses.append(review['time_s'])
                break
        else:
            report=check_peers(candidate,pose,distance,margin=margin,step=step)
            if report['passed']:
                return dict(paths=candidate,report=report,terminal_delay_s=delay,
                            anchor=len(chain['time_s'])-1)
            witnesses.append(report['time_s'])
    return None


def _yield_between_waits(path, allowed, conflict, duration, tick):
    """Shift the conflicting work only, preserving the next reservation."""
    events=path['events']
    times=path['time_s']
    free=[]
    for i in sorted(set(allowed)):
        e=events[i]
        if e['phase']!='wait' or e.get('task') is not None:continue
        j=times.index(e['start'])
        if times[j+1]==e['end'] and tuple(path['q7'][j])==tuple(path['q7'][j+1]):
            free.append(e)
    for left,right in zip(free,free[1:]):
        start,end=left['end'],right['start']
        if not start<=conflict<=end:continue
        cap=right['end']-end-.001
        if cap<=0:return
        for delta in dict.fromkeys(min(cap,d) for d in (duration,tick,-tick,-duration)):
            if left['start']+.001>=start+delta:continue
            def shift(t):
                return t+delta if start<=t<=end else t
            candidate=dict(path,time_s=[shift(t) for t in times],
                           events=[dict(e,start=shift(e['start']),end=shift(e['end'])) for e in events])
            _check_clock(candidate)
            yield delta,candidate
        return



def _recover_air_slack(robot, path, pause_end, conflict, delay, qualified):
    """Repay insertion delay before a shared passage, restoring the next idle slot."""
    from .insertions import _check_clock
    pause=next((e for e in path['events'] if e['phase']=='wait' and e.get('task') is None
                and abs(e['end']-pause_end)<1e-8),None)
    if pause is None or conflict>=pause['start']:
        return None
    t,q=path['time_s'],path['q7']
    index={s:i for i,s in enumerate(t)}
    a,b=index[pause['start']],index[pause['end']]
    if any(tuple(v)!=tuple(q[a]) for v in q[a:b+1]):
        return None
    gain=np.zeros(len(t))
    left=delay
    for e in path['events']:
        if e['start']>=conflict or left<=1e-9:break
        if e['phase'] not in ('air','enter','exit'):continue
        for i in range(index[e['start']],index[e['end']]):
            if t[i+1]>conflict or left<=1e-9:break
            old=t[i+1]-t[i]
            dt=qualified(robot,e['tool'],q[i],q[i+1],old)
            if isfinite(dt) and 0<dt<old:
                gain[i+1]=min(left,old-dt)
                left-=gain[i+1]
    saved=float(gain.sum())
    if saved<=1e-9:return None
    gain[a+1]=-saved
    clock=(np.asarray(t)-gain.cumsum()).tolist()
    clock[a+1:]=t[a+1:]
    events=[dict(e,start=clock[index[e['start']]],end=clock[index[e['end']]]) for e in path['events']]
    revised=dict(path,time_s=clock,events=events)
    _check_clock(revised)
    return revised,saved


def _reserve_park_group(paths,r,trip,wait,pose,distance,margin,step,tick):
    """Try a closed group inside the first wait, then delay the old clock as a unit."""
    from .window_schedule import _slice,_join
    from .fleet_launch import delayed
    _check_clock(trip)
    path=paths[r]
    length=trip['time_s'][-1]
    park=tuple(path['q7'][0])
    if (tuple(trip['q7'][0])!=park or tuple(trip['q7'][-1])!=park
            or wait>=path['time_s'][-1] or not wait>0):
        return None
    if any(tuple(x)!=park for x,t in zip(path['q7'],path['time_s']) if t<=wait):
        return None
    suffix=_slice(path,wait,path['time_s'][-1])
    rejected=[]
    slack=max(0.,wait-length)
    lower=max(0.,length-wait)
    def starts():
        for k in range(ceil(slack/tick)+1):
            yield max(0.,slack-k*tick),lower
        for k in range(1,ceil((length-lower)/tick)+1):
            yield 0.,min(length,lower+k*tick)
    for start,delay in starts():
        new=delayed(trip,start)
        # Original motions retain their relative times after the insertion.
        # Screen just the new interval, then recompute the full joint proof.
        others={h:delayed(p,delay) for h,p in paths.items() if h!=r}
        probes=[x['time_s'] for x in rejected[-8:] if start<=x['time_s']<=start+length]
        probes.extend(np.arange(start,start+length,.25))
        for h,p in others.items():
            report=_sample_peers({r:new,h:p},pose,distance,margin,probes)
            if not report['passed']:break
        else:
            gap=wait+delay-start-length
            others[r]=_join([new,delayed(suffix,gap if gap>1e-10 else 0.)])
            report=check_peers(others,pose,distance,margin=margin,step=step)
            if report['passed']:
                return dict(paths=others,report=report,joint_verified=True,advance_s=wait-start,
                            group_start_s=start,clock_delay_s=delay,rejected=rejected,forecasts={})
        rejected.append(dict(report,group_start_s=start,clock_delay_s=delay))
    return None


def schedule_trip(paths, recovery, pose, distance, *, waits=(), shift_step=.5,
                  margin=.007, step=.05, forecast=None, peer_waits=None, qualified_air_duration=None):
    """Insert one statically checked excursion, preserving all protected waits.

    Minimize the fleet finish time over the sampled shifts. Prefer restoring
    downstream reservations at equal finish time. Never commit a failed shift.
    """
    if recovery['stage']!='static_pass' or not isfinite(shift_step) or shift_step<=0:
        raise ValueError('Expected a qualified trip and positive shift step')
    r,i,x = recovery['robot'],recovery['anchor'],recovery['trip']
    tasks = {e['task'] for e in x['events'] if e['phase']=='glue'}
    if any(e['phase']=='glue' and e['task'] in tasks for p in paths.values() for e in p['events']):
        raise ValueError('Task already assigned in fleet')
    path = paths[r]
    path,waits=_continuous_waits(path,sorted(set(waits)))
    t = path['time_s'][i]
    duration = x['time_s'][-1]
    if (len(tasks)>1 and 0 in waits and path['events'][0]['phase']=='wait'
            and path['events'][0].get('task') is None and path['events'][0]['end']==t
            and len(waits)==1 and peer_waits is not None):
        group=_reserve_park_group(paths,r,x,t,pose,distance,margin,step,shift_step)
        if group:return group
    slack = [path['events'][j] for j in waits]
    before = [e for e in slack if e['end']<=t]
    after = [e for e in slack if e['start']>=t]
    cap = min(duration,before[-1]['end']-before[-1]['start']) if before else 0.
    tail = after[0]['end']-after[0]['start'] if after else 0.
    shifts = {0.,cap,min(cap,max(0.,duration-tail))}
    shifts.update(k*shift_step for k in range(1,ceil(cap/shift_step)) if k*shift_step<cap)
    rejected = []
    def alternative(shift):
        candidate = dict(paths)
        candidate[r] = insert_trip(path,x,i,waits=waits,advance_s=shift)
        return candidate
    queue = sorted(shifts,reverse=True)
    if (before and before[-1]['end']==t and before[-1]['phase']=='wait'
            and before[-1].get('task') is None):
        available=t-before[-1]['start']
        if available>duration+1.e-9:
            # Keep the former slot first, then try the beginning and centre
            # of the same idle interval before delaying other strokes.
            queue[1:1]=[available,(available+duration)*.5]
    scores = {}
    def rank_remaining(conflict):
        # Completion time is the primary key. A singleton cannot move
        # under any risk score. Score tied groups only if reached.
        groups={}
        for delta in queue[1:]:
            span=max(p['time_s'][-1] for p in alternative(delta).values())
            groups.setdefault(round(span,9),[]).append(delta)
        for span in sorted(groups):
            choices=groups[span]
            if len(choices)==1:
                yield choices[0]
                continue
            order=[]
            for delta in choices:
                prediction=forecast(alternative(delta),conflict['pair'],conflict['time_s'])
                risk=prediction['collision_risk_score'] if prediction else None
                if risk is not None and not 0<=risk<=1:
                    raise ValueError('Invalid risk score')
                scores[delta]=risk
                order.append((risk if risk is not None else 1.,-delta))
            for _,negative in sorted(order):
                yield -negative

    shifts_left=iter(queue)
    while (shift:=next(shifts_left,None)) is not None:
        candidate = alternative(shift)
        result=None
        if sum(len(p['time_s']) for p in candidate.values())>1000:
            end=max(p['time_s'][-1] for p in candidate.values())
            probes=[row['time_s'] for row in rejected[-8:] if row['time_s']<=end]
            probes.extend(np.arange(0.,end,.25))
            result=_sample_peers(candidate,pose,distance,margin,probes)
        if result is None or result['passed']:
            result = check_peers(candidate,pose,distance,margin=margin,step=step)
        if result['passed']:
            return dict(joint_verified=True,paths=candidate,advance_s=shift,
                        report=result,rejected=rejected,forecasts=scores)
        rejected.append(dict(result,advance_s=shift))
        if forecast is not None and len(rejected)==1 and len(queue)>2:
            shifts_left=rank_remaining(result)
    if qualified_air_duration and after and tail>duration+1e-9:
        failed=next(row for row in rejected if row['advance_s']==0.)
        if r in failed['pair'] and t<failed['time_s']:
            test=alternative(0.)
            repaired=_recover_air_slack(r,test[r],after[0]['end'],failed['time_s'],
                                        duration,qualified_air_duration)
            if repaired:
                test[r],saved=repaired
                report=check_peers(test,pose,distance,margin=margin,step=step)
                if report['passed']:
                    return dict(joint_verified=True,paths=test,advance_s=0.,report=report,
                                rejected=rejected,forecasts=scores,air_saved_s=saved)
                rejected.append(dict(report,air_saved_s=saved))
    if peer_waits is not None:
        # The peer may have a usable pause after our insertion, before contact.
        failed=next(row for row in rejected if row['advance_s']==0.)
        if r in failed['pair']:
            peer=next(k for k in failed['pair'] if k!=r)
            other=paths[peer]
            for delta,adjusted in _yield_between_waits(other,peer_waits(peer,other),
                                                       failed['time_s'],duration,shift_step):
                test=alternative(0.)
                test[peer]=adjusted
                times=[failed['time_s'],*np.arange(0.,max(p['time_s'][-1] for p in test.values()),.25)]
                if not _sample_peers(test,pose,distance,margin,times)['passed']:continue
                report=check_peers(test,pose,distance,margin=margin,step=step)
                if report['passed']:
                    return dict(joint_verified=True,paths=test,advance_s=0.,report=report,
                                rejected=rejected,forecasts=scores,peer_shift_s={peer:delta})
        if unassigned_park(path):
            from .fleet_launch import reserve_chains
            def rank(pair_paths,pair,t):
                score=forecast(pair_paths,pair,t)
                return score['collision_risk_score'] if score else None
            # A first trip has no preceding air motion to shift. Recompute
            # launch offsets while preserving all internal commands and waits.
            launch=reserve_chains(dict(paths=alternative(0.),source_selections=[],pending_connections=[]),
                                  pose,distance,step_s=shift_step,margin=margin,
                                  forecast=rank if forecast else None)
            if launch['joint_verified']:
                report=launch['report'] if step==.05 else check_peers(
                    launch['paths'],pose,distance,margin=margin,step=step)
                if report['passed']:
                    return dict(joint_verified=True,paths=launch['paths'],advance_s=0.,
                                launch_offsets=launch['starts'],report=report,rejected=rejected,forecasts=scores)
        if not unassigned_park(path):
            slot=_terminal_slot(paths,r,x,pose,distance,margin,step,shift_step)
            if slot:
                return dict(slot,joint_verified=True,advance_s=0.,rejected=rejected,forecasts=scores)
        # Preserve the pre-insertion history by moving only the shared suffix.
        candidate=dict(paths)
        candidate[r]=insert_trip(path,x,i)
        pauses={}
        for rid,p in paths.items():
            if rid==r or p['time_s'][-1]<=t:
                continue
            indices=[k for k in peer_waits(rid,p) if p['events'][k]['start']<=t]
            if indices:
                k=max(indices)
                candidate[rid]=_extend_pause(p,k,duration)
                pauses[rid]=k
        if pauses:
            result=check_peers(candidate,pose,distance,margin=margin,step=step)
            if result['passed']:
                return dict(joint_verified=True,paths=candidate,advance_s=0.,
                            report=result,rejected=rejected,forecasts=scores,
                            extended_pauses=pauses)
            rejected.append(dict(result,extended_pauses=pauses))
        # An active arm can still have spare time before the fleet finishes.
        # Rephase whole chains only after prefix-preserving repairs fail.
        if not unassigned_park(path):
            from .fleet_launch import reserve_chains
            base=alternative(0.)
            finish=max(p['time_s'][-1] for p in base.values())
            def predict(pair_paths,pair,when):
                value=forecast(pair_paths,pair,when)
                return value['collision_risk_score'] if value else None
            launch=reserve_chains(dict(paths=base,source_selections=[],pending_connections=[]),
                pose,distance,step_s=shift_step,margin=margin,max_trials=32,
                finish_limit_s=finish,forecast=predict if forecast else None)
            if launch['joint_verified']:
                report=launch['report'] if step==.05 else check_peers(
                    launch['paths'],pose,distance,margin=margin,step=step)
                if report['passed']:
                    return dict(joint_verified=True,paths=launch['paths'],advance_s=0.,
                                launch_offsets=launch['starts'],report=report,rejected=rejected,forecasts=scores)
            slot=_terminal_slot(paths,r,x,pose,distance,margin,step,shift_step,extend=True)
            if slot:
                return dict(slot,joint_verified=True,advance_s=0.,rejected=rejected,forecasts=scores)
    return dict(joint_verified=False,rejected=rejected,forecasts=scores)


def _compare_active_insertions(current,task,curve,pool,arms,clearance,duration_for,
                               pose,distance,allowed_waits,forecast,incumbent,max_connections):
    """Compare a new critical launch to direct insertions on moving arms."""
    from .route_recovery import recover_trip
    best=incumbent['report']['makespan_s']
    winner=None
    seen=set()
    for rank,seed in enumerate(pool):
        r,t=seed['robot'],seed['tool']
        if unassigned_park(current[r]) or 'process' in seed or (r,t) in seen:
            continue
        seen.add((r,t))
        accepted=[]
        def verify(candidate):
            result=schedule_trip(current,candidate,pose,distance,waits=allowed_waits(r,current[r]),
                                 peer_waits=allowed_waits,forecast=forecast)
            if result['joint_verified'] and result['report']['makespan_s']<best:
                accepted.append(result)
                return True
            return False
        trial=recover_trip(task,curve,current[r],arms[r,t],seed,lambda q:clearance(r,t,q),
                           lambda x,y,g:duration_for(r,t,x,y,g),accept_trip=verify,
                           max_connections=max_connections,staged_anchors=2,
                           clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
        if accepted:
            best=accepted[-1]['report']['makespan_s']
            winner=(rank,seed,trial,accepted[-1])
    return winner


def _shared_park_trip(path, trips, *, same_mount=False):
    """Join whole strokes at identical valve-off states inside a launch wait.

    Each kept edge retains its original outlet and interval. Parts of
    the final dry return may be traversed backwards to reach the first
    entry. No straight chord is substituted for an existing motion.
    """
    from .window_schedule import _join
    lead,tail=path['events'][0],path['events'][-1]
    t,q=path['time_s'],path['q7']
    if (lead['phase']!='wait' or lead.get('task') is not None or
            tail['phase']!='exit' or not tail.get('tool') or tuple(q[-1])!=tuple(q[0])):
        return
    if len(trips)<2:return
    tasks=set()
    for trip in trips:
        events=trip['events']
        if [e['phase'] for e in events]!=['air','glue','exit']:return
        tool=events[1].get('tool')
        if not tool or (not same_mount and tool!=tail['tool']):return
        if any(e.get('tool')!=tool for e in events):return
        if tuple(trip['q7'][0])!=tuple(trip['q7'][-1]):return
        tasks.add(events[1]['task'])
    if len(tasks)!=len(trips):return
    last={tuple(v):k for k,v in enumerate(q) if t[k]>=tail['start']}
    f=last.get(tuple(trips[0]['q7'][0]))
    g=last.get(tuple(trips[-1]['q7'][-1]))
    if f is None or g is None:return
    lo=[0]*len(trips)
    hi=[len(p['q7'])-1 for p in trips]
    saved=0.
    for m,(first,second) in enumerate(zip(trips,trips[1:])):
        a,b=first['time_s'],second['time_s']
        left={}
        for i,x in enumerate(first['q7']):
            if a[i]>first['events'][-1]['start']:
                left.setdefault(tuple(x),i)
        gates=[(a[-1]-a[left[tuple(x)]]+b[j],left[tuple(x)],j)
               for j,x in enumerate(second['q7'])
               if b[j]<second['events'][0]['end'] and tuple(x) in left]
        if not gates:return
        gain,hi[m],lo[m+1]=max(gates)
        saved+=gain
    if saved<=0:return
    parts=[]
    if f<len(t)-1:
        parts.append(dict(time_s=[t[-1]-u for u in t[f:][::-1]],q7=q[f:][::-1],
            events=[dict(tail,start=0.,end=t[-1]-t[f],phase='air',task=trips[0]['events'][1]['task'])]))
    for p,i,j in zip(trips,lo,hi):
        clock=p['time_s']
        u=[v-clock[i] for v in clock[i:j+1]]
        events=[dict(e,start=e['start']-clock[i],end=e['end']-clock[i]) for e in p['events']]
        events[0]['start']=0.
        events[-1].update(phase='air',end=u[-1])
        parts.append(dict(time_s=u,q7=p['q7'][i:j+1],events=events))
    if g<len(t)-1:
        parts.append(dict(time_s=[u-t[g] for u in t[g:]],q7=q[g:],
            events=[dict(tail,start=0.,end=t[-1]-t[g],task=trips[-1]['events'][1]['task'])]))
    else:
        parts[-1]['events'][-1]['phase']='exit'
    group=_join(parts)
    if group['time_s'][-1]<=lead['end']:
        return group,saved


def _park_groups(path,trips,r,arms,limit):
    # Use a bounded set of orders, grouping nozzle choices before switching.
    # Only outlets on the same rigid assembly may share a dry motion.
    if len(trips)<2 or path['events'][0]['phase']!='wait':return
    tip=path['events'][-1].get('tool')
    if not tip:return
    ref=arms.get((r,tip)) if arms else None
    def compatible(t):
        if t==tip:return True
        if ref is None or (r,t) not in arms:return False
        return np.array_equal(ref.mount,arms[r,t].mount)
    work=[p for p in trips[:limit] if all(compatible(e.get('tool')) for e in p['events'])]
    work.sort(key=lambda p:(p['events'][0]['tool']!=tip,p['events'][0]['tool']))
    for size in range(len(work),1,-1):
        for group in islice(combinations(work,size),limit):
            proposal=_shared_park_trip(path,group,same_mount=ref is not None)
            if proposal:yield proposal


def retry_peer_conflicts(fleet, rejected, pose, distance, *, forecast=None, limit=32,
                         qualified_air_duration=None, arms=None):
    """Reinsert same-run closed excursions after reservation times change."""
    if not rejected or not fleet['pending'] or limit<=0:
        return fleet
    current=fleet
    tested=0
    accepted=[]
    proposals=sorted(rejected,key=lambda v:v['trip']['time_s'][-1])
    by_robot={}
    for item in proposals:
        if item.get('stage')=='static_pass':
            by_robot.setdefault(item['robot'],[]).append(item['trip'])
    for r,trips in by_robot.items():
        initial=current['paths'][r]
        for group,saved in _park_groups(initial,trips,r,arms,limit):
            if tested>=limit//2:break
            tasks=[e['task'] for e in group['events'] if e['phase']=='glue']
            if not set(tasks)<=set(current['pending']):continue
            tested+=1
            outcome=_reserve_park_group(current['paths'],r,group,initial['events'][0]['end'],
                                        pose,distance,.007,.025,.5)
            if outcome is None:continue
            accepted.append(dict(robot=r,tasks=tasks,anchor=0,advance_s=outcome['advance_s'],
                                 shared_dry_s=saved,group_start_s=outcome['group_start_s']))
            current=dict(current,paths=outcome['paths'],report=outcome['report'],
                         pending=[k for k in current['pending'] if k not in tasks])
            break
    for proposal in proposals:
        if tested>=limit:break
        r=proposal['robot']
        trip=proposal['trip']
        tasks=[e['task'] for e in trip['events'] if e['phase']=='glue']
        if not tasks or not set(tasks)<=set(current['pending']):continue
        path=current['paths'][r]
        origin=tuple(trip['q7'][0])
        if origin!=tuple(trip['q7'][-1]):continue
        waits=[i for i,e in enumerate(path['events']) if e['phase']=='wait' and e.get('task') is None]
        for i,(t,q) in enumerate(zip(path['time_s'],path['q7'])):
            if tested>=limit:break
            if tuple(q)!=origin:continue
            if not any(e['phase'] in ('air','enter','exit') and e['start']<=t<=e['end']
                       for e in path['events']):continue
            tested+=1
            outcome=schedule_trip(current['paths'],dict(proposal,anchor=i),pose,distance,
                                  waits=waits,step=.025,forecast=forecast,
                                  qualified_air_duration=qualified_air_duration)
            if not outcome['joint_verified']:continue
            accepted.append(dict(robot=r,tasks=tasks,anchor=i,advance_s=outcome['advance_s'],
                                 air_saved_s=outcome.get('air_saved_s',0.)))
            current=dict(current,paths=outcome['paths'],report=outcome['report'],
                         pending=[k for k in current['pending'] if k not in tasks])
            break
    return dict(current,peer_retry=dict(tested=tested,accepted=accepted))


def detachable_strokes(path):
    """Find complete single-bead loops with identical dry boundary poses."""
    events=path['events']
    at=dict(zip(path['time_s'],map(tuple,path['q7'])))
    dry={'air','exit','enter'}
    for i,e in enumerate(events):
        if e['phase']!='glue':continue
        left={}
        for j in range(i,0,-1):
            if j<i and events[j]['phase'] not in dry:break
            if events[j-1]['phase'] in dry:
                left[at[events[j]['start']],events[j-1]['tool']]=j
        best=None
        for j in range(i,len(events)-1):
            if j>i and events[j]['phase'] not in dry:break
            if events[j+1]['phase'] not in dry:continue
            a=left.get((at[events[j]['end']],events[j+1]['tool']))
            if a is None:continue
            span=events[j]['end']-events[a]['start']
            if best is None or span>best[0]:best=(span,a,j)
        if best:yield (i,*best)


def bypass_stroke(path,index,duration,clearance):
    """Replace one stroke and adjacent same-outlet air by a certified dry chord."""
    from .park_links import shortcut
    events=path['events']
    e=events[index]
    if e['phase']!='glue':raise ValueError('Expected one dispensing event')
    def dry(x):
        return x['phase'] in ('air','enter','exit') and x['tool']==e['tool']
    left=right=index
    while left and dry(events[left-1]):left-=1
    while right+1<len(events) and dry(events[right+1]):right+=1
    for a,b in dict.fromkeys([(left,right),(left,index),(index,right),(index,index)]):
        start,end=events[a]['start'],events[b]['end']
        air=dict(phase='air',task=None,tool=e['tool'],start=start,end=end)
        dry_path=dict(path,events=[dict(x,task=None) if x['task']==e['task'] else x
                                  for x in events[:a]+[air]+events[b+1:]])
        link=dict(event=a,i=path['time_s'].index(start),j=path['time_s'].index(end))
        result=shortcut(dry_path,link,duration,clearance)
        if result:return result
    return None


def donor_clocks(paths,donor,receiver,span,pose,distance,*,step=.025):
    """Restore part of a donor's prior pause if its new suffix hits a fixed peer.

    The receiver's clock is unknown until insertion. Every surviving proposal
    still requires schedule_trip's all-pair review, including the receiver.
    """
    fixed={r:p for r,p in paths.items() if r!=receiver}
    if len(fixed)<2:
        yield 0.,paths
        return
    end=max(p['time_s'][-1] for p in fixed.values())
    grid=np.arange(0.,end,10*step)
    conflict=_sample_peers(fixed,pose,distance,.007,grid)
    if conflict['passed']:
        yield 0.,paths
        return
    if donor not in conflict['pair']:return
    path=paths[donor]
    when=conflict['time_s']
    pause=next((i for i in reversed(range(len(path['events'])))
                if path['events'][i]['phase']=='wait' and path['events'][i]['task'] is None
                and path['events'][i]['end']<=when),None)
    if pause is None:return
    # Approach the old reservation from the fast side at decreasing steps.
    near=np.arange(max(0.,when-span),min(end,when+span+step),step)
    for gain in (10*step,4*step,2*step,step):
        if gain>=span:continue
        delay=span-gain
        shifted=_extend_pause(path,pause,delay)
        test={**fixed,donor:shifted}
        if not _sample_peers(test,pose,distance,.007,near)['passed']:continue
        if _sample_peers(test,pose,distance,.007,grid)['passed']:
            yield delay,{**paths,donor:shifted}


def rebalance_strokes(fleet,curves,arms,clearance,duration,pose,distance,*,centre_y,
                      limit,forecast=None,progress=None,dry_duration=None,allowed_owners=None):
    """Move a bottleneck stroke only after qualifying both complete timelines."""
    from .trace_proposals import trace_proposals
    from .window_schedule import _slice,_join
    from .route_recovery import recover_trip
    from .launch_alignment import overlap
    paths=fleet['paths']
    if limit<=0 or fleet['pending'] or not fleet['report']['passed'] or len(paths)<2:return fleet
    end=max(p['time_s'][-1] for p in paths.values())
    donor=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[donor]
    if any(q['time_s'][-1]>=end for r,q in paths.items() if r!=donor):return fleet
    before=overlap(paths)[0]
    events=p['events']
    options=sorted(detachable_strokes(p),key=lambda x:-x[1])
    if dry_duration is not None:
        loops={x[0] for x in options}
        options.extend(sorted(((i,e['end']-e['start'],None,None)
                    for i,e in enumerate(events) if e['phase']=='glue' and i not in loops),
                    key=lambda item:-item[1]))
    attempts=0
    for i,span,a,b in options:
        e=events[i]
        k,tool=e['task'],e['tool']
        source=arms[donor,tool]
        first,last=[p['time_s'].index(e[t]) for t in ('start','end')]
        mode=dict(process=dict(q7=p['q7'][first:last+1]))
        for r in sorted(paths,key=lambda h:paths[h]['time_s'][-1]):
            if r==donor or (r,tool) not in arms:continue
            if allowed_owners is not None and r not in allowed_owners[k]:continue
            target=arms[r,tool]
            if (target.base_zero[1,3]-centre_y)*(source.base_zero[1,3]-centre_y)<=0:continue
            proposal=next(trace_proposals(mode,source,target,curves[k],centre_y=centre_y,
                                          radius=.19,allow_joint_reach=True),None)
            if proposal is None:continue
            if attempts>=limit:return fleet
            if a is None:
                nodes=proposal['process']['q7']
                if not all(clearance(r,tool,np.asarray(nodes[j]))>=.001 for j in (0,-1,len(nodes)//2)):
                    continue
                bypass=bypass_stroke(p,i,lambda t,x,y:dry_duration(donor,t,x,y),
                                     lambda t,q:clearance(donor,t,q))
                if not bypass:continue
                reduced=bypass['path']
                span=bypass['saved_s']
            else:
                head=_slice(p,0.,events[a]['start'])
                tail=_slice(p,events[b]['end'],end)
                reduced=_join([head,tail])
                for event in reduced['events']:
                    if event['task']==k:
                        event['task']=None
            attempts+=1
            if progress:progress(dict(stage='fleet_transfer',task_id=k,robot_id=r,source_robot=donor))
            reduced_paths={**paths,donor:reduced}
            clocks=list(donor_clocks(reduced_paths,donor,r,span,pose,distance))
            if not clocks:
                if progress:
                    progress(dict(stage='fleet_transfer_rejected',task_id=k,robot_id=r,source_robot=donor,
                                  failure='donor_conflict'))
                continue
            waits=[j for j,w in enumerate(paths[r]['events']) if w['phase']=='wait' and w['task'] is None]
            review=None
            reasons=set()
            def accept(candidate):
                nonlocal review
                for delay,clock in clocks:
                    proposed=schedule_trip(clock,candidate,pose,distance,waits=waits,step=.025,forecast=forecast)
                    if not proposed['joint_verified']:
                        reason='peer_conflict'
                    elif proposed['report']['makespan_s']>=end-1e-7:
                        reason='no_time_gain'
                    elif overlap(proposed['paths'])[0]<before:
                        reason='overlap_loss'
                    else:
                        review=dict(proposed,donor_wait_s=delay)
                        return True
                    reasons.add(reason)
                if progress:
                    progress(dict(stage='fleet_transfer_retry',task_id=k,robot_id=r,source_robot=donor,
                                  anchor=candidate['anchor'],failure=reason))
                return False
            trial=recover_trip(k,curves[k],paths[r],target,dict(robot=r,tool=tool),
                    lambda q:clearance(r,tool,q),lambda x,y,g:duration(r,tool,x,y,g),
                    process_hint=proposal['process'],anchors=6,staged_anchors=1,accept_trip=accept)
            if review is None:
                if progress:
                    progress(dict(stage='fleet_transfer_rejected',task_id=k,robot_id=r,source_robot=donor,
                                  failure='+'.join(sorted(reasons)) or trial['stage']))
                continue
            updated=review['paths']
            tasks=[g['task'] for path in updated.values() for g in path['events'] if g['phase']=='glue']
            if sorted(tasks)!=sorted(curves):raise ValueError('Transfer changed task coverage')
            return dict(fleet,paths=updated,report=review['report'],stroke_transfer=dict(
                task=k,source=donor,robot=r,tool=tool,attempts=attempts,samples=trial['samples'],
                source_repair='dry_chord' if a is None else 'closed_loop',
                removed_s=span,restored_wait_s=review['donor_wait_s'],
                saved_s=end-review['report']['makespan_s']))
    return fleet


def _recovery_priority(choices, rank, estimate):
    """Preserve rare arm options before comparing incremental time costs."""
    if rank>=len(choices):return (3,)
    proposal=choices[rank]
    tier=0 if proposal.get('bridges') else 1 if 'process' in proposal else 2
    if tier==2:return (tier,proposal.get('score',0.))
    # Count distinct arms, not repeated postures of one arm. Ignore raw
    # seeds that have yet to produce a continuous process proposal.
    arms={x['robot'] for x in choices if 'process' in x or x.get('bridges')}
    if tier==1 and estimate:return (tier,len(arms),*estimate(proposal))
    return (tier,len(arms),proposal.get('score',0.))


def _rank_entries(choices, estimate):
    """Keep unconnected modes available after the timed entry alternatives."""
    linked=[m for m in choices if m.get('bridges')]
    if not linked:
        return []
    costs={}
    if estimate:
        for m in linked:
            scored=[(estimate(dict(m,bridges=[b])),b) for b in m['bridges']]
            scored.sort(key=lambda row:row[0])
            costs[id(m)]=scored[0][0]
            m['bridges']=[b for _,b in scored]
        linked.sort(key=lambda m:costs[id(m)])
    choices[:]=linked+[m for m in choices if not m.get('bridges')]
    return [dict(robot=m['robot'],tool=m['tool'],mode_id=m.get('mode_id'),
                 time_estimate_s=costs.get(id(m))) for m in linked]


def recover_missing(paths, curves, arms, clearance, duration_for, pose, distance,
                    *, allowed_waits, max_trials=32, on_attempt=None, forecast=None,
                    on_accept=None, max_connections=4, process_modes=(), entry_budget=0,
                    reflection_plane_y_m=None, opening_search=None, geometry=None, search_state=None,
                    trace_history=None, on_trace_finish=None, projection_paths=None, axis_speeds=None,
                    qualified_air_duration=None, entry_solver=None, deferred=None, allowed_owners=None,
                    stroke_repair=None):
    """Repair uncovered tasks in a current-run fleet, reranking after each success.

    The initial fleet must already be qualified. Callbacks for clearance and
    timing receive robot and tool before their usual arguments. Only candidate
    arms provided by the station may participate.
    """
    from .route_recovery import local_entry_pools, recover_trip
    def allowed(task, robot):
        return allowed_owners is None or robot in allowed_owners[task]
    planned=[]
    for robot,path in paths.items():
        for e in path['events']:
            if e['phase']=='glue':
                task=e['task']
                if task in curves and not allowed(task,robot):
                    raise ValueError(f'SAME_SIDE_FORBIDDEN: {task} -> {robot}')
                planned.append(task)
    if len(set(planned))!=len(planned) or not set(planned)<=set(curves):
        raise ValueError('Fleet tasks do not match source curves')
    current = dict(paths)
    pending = {k:v for k,v in curves.items() if k not in planned}
    def remember_conflict(robot,trip):
        jobs=tuple(e['task'] for e in trip['events'] if e['phase']=='glue')
        if not all(allowed(k,robot) for k in jobs):return
        key=(robot,jobs,tuple(trip['q7'][0]))
        if key not in deferred or trip['time_s'][-1]<deferred[key]['trip']['time_s'][-1]:
            deferred[key]=dict(stage='static_pass',robot=robot,trip=trip)
    static_failures=set()
    from .body_field import BlockedPoseOrder
    rank_expansion=BlockedPoseOrder(geometry) if geometry is not None else None
    turn_scores={}
    branched=set()
    searched=set()
    entry_left={r:entry_budget for r in current}
    entries={}
    log = []
    report = None
    process_modes=[m for m in process_modes if m['task_id'] in curves and allowed(m['task_id'],m['robot_id'])]
    traces={}
    def trace_key(v):
        key=(v['robot'],v['tool'],v['task'])
        if 'entry_pose' in v:
            return (*key,'blocked',*v['entry_pose'])
        return (*key,'local') if v.get('local_turn') else key
    projected=[]
    longer_links={}
    from copy import deepcopy
    stroke_done=bool((search_state or {}).get('stroke_done'))
    residual=deepcopy((search_state or {}).get('residual'))
    cursor=(search_state or {}).get('projection_cursor',0)
    if search_state is not None and not cursor:
        if deferred is not None:
            for item in search_state.get('deferred',()):
                remember_conflict(item['robot'],item['trip'])
        # Only committed insertions are resumable. Keep the remaining entry
        # budget and the same search frontier as the uninterrupted next round.
        entry_left=dict(search_state['entry_left'])
        searched=set(search_state['searched'])
        entries={tuple(k):v for k,v in search_state['entries']}
        branched={tuple(k) for k in search_state['branched']}
        turn_scores={k:np.asarray(v) for k,v in search_state.get('turn_scores',{}).items()}
        static_failures={tuple(tuple(v) if isinstance(v,list) else v for v in k)
                         for k in search_state['static_failures']}
        traces={trace_key(v):v for v in search_state['traces'] if allowed(v['task'],v['robot'])}
        projected=[s for s in search_state['projected'] if allowed(s['task'],s['robot'])]
        longer_links=dict(search_state.get('longer_links',{}))
        if not search_state['opening_available']:
            opening_search=None
    elif pending and reflection_plane_y_m is not None and max_trials:
        from .trace_proposals import propagate_traces
        from itertools import chain
        from copy import deepcopy
        original=paths if projection_paths is None else projection_paths
        original_tasks={e['task'] for p in original.values() for e in p['events'] if e['phase']=='glue'}
        sources=[dict(task=m['task_id'],robot=m['robot_id'],tool=m['tool_symbol'],
                      mode_id=m['mode_id'],process=m['process']) for m in process_modes
                 if m['task_id'] in curves and m['task_id'] not in original_tasks and m['robot_id'] in current
                 and (m['robot_id'],m['tool_symbol']) in arms
                 and m['body_self_verified'] and m['current_numeric_pass']]
        # Freeze only when the cheaper insertion passes finish. Otherwise
        # those newly scheduled strokes would be solved again as targets.
        trace_tasks=(search_state or {}).get('trace_tasks')
        def trace_pass():
            nonlocal trace_tasks
            if trace_tasks is None:
                trace_tasks=sorted(set(curves)-set(pending))
            donors=set(trace_tasks)
            # A resumed clock can already contain results of this pass.
            # They must reappear at the same wave and cursor, not as donors
            # at the start. Only the open-valve events seed propagation.
            snapshot={r:dict(p,events=[e for e in p['events']
                       if e['phase']=='glue' and e['task'] in donors])
                       for r,p in current.items()}
            yield from propagate_traces(snapshot,curves,sources,arms,
                           centre_y=reflection_plane_y_m,clearance=clearance,
                           duration=duration_for,limit=max_trials,progress=on_attempt,
                           completed=trace_history,on_finish=on_trace_finish,allowed_owners=allowed_owners,
                           connect_to=lambda k,r:current[r] if original_tasks and k in pending else None)
        from .access_proposals import approach_order,approach_trip,extension_passes,queue_obstructed
        missing={k:v for k,v in curves.items() if k not in original_tasks}
        # Finish inexpensive probes first. Keep the failed endpoint indices
        # tied to the original launch, even if another option later succeeds.
        # Removing such indices on resume would shift the trace cursor.
        retries=list((search_state or {}).get('endpoint_retries',()))
        blocked=list((search_state or {}).get('blocked_retries',()))
        reserve=[]
        remote_traces=list((search_state or {}).get('remote_traces',()))
        def access_passes():
            if not original_tasks:return
            proposals=[]
            for i,option in enumerate(approach_order(original,missing,arms,axis_speeds,min(max_trials,3),
                                                     reserve=reserve,allowed_owners=allowed_owners)):
                proposals.append(option)
                yield dict(option,probe_index=i)
            for i in retries:
                yield dict(proposals[i],endpoint_retry=True)
            for i in blocked:
                yield dict(proposals[i],blocked_retry=True)
        frontier=deepcopy((search_state or {}).get('frontier',
            dict(queue=[],before=sorted(missing),wave=0,done=False)))
        extensions=extension_passes(lambda:current,pending,arms,axis_speeds,frontier,max_trials,
                                    allowed_owners=allowed_owners)
        def distant_pass():
            # The local proximity score is not a reachability constraint.
            yield from sorted(reserve,key=lambda v:v['access_seed']['approach_bound_s'])
        for n,item in enumerate(chain(sources,access_passes(),extensions,distant_pass(),trace_pass()),1):
            if not allowed(item['task'],item['robot']):continue
            trial=item.pop('initial_trip',None)
            local='access_seed' in item
            if n>len(sources) and not local:projected.append(item)
            task,r,t=item['task'],item['robot'],item['tool']
            if n<=cursor or task not in pending or not original_tasks:continue
            if on_attempt:
                on_attempt(dict(stage='early_connection',task=task,robot=r,tool=t))
            # Only the nearest dry anchor for each sampled point. Failure
            # leaves the full search and opening budgets untouched.
            if local:
                hints=[]
                trial=approach_trip(original[r],current[r],pending[task],arms[r,t],item,
                    lambda q:clearance(r,t,q),lambda a,b,g:duration_for(r,t,a,b,g),
                    getattr(clearance,'upper_bound_m',np.inf),
                    repair=bool(item.get('endpoint_retry') or item.get('blocked_retry')),
                    on_trace=hints.append if item['access_seed'].get('distant') else None)
                if hints and trial['stage']=='connection':
                    remote_traces.append(dict(hints[0],mode_id=item['mode_id']))
                if 'anchor_q' in item and not item.get('endpoint_retry') and trial['stage']=='endpoint':
                    frontier['queue'].append(dict(item,endpoint_retry=True))
                if 'anchor_q' in item and trial['stage']=='blocked':
                    queue_obstructed(frontier,item)
                if 'probe_index' in item:
                    if trial['stage']=='endpoint':retries.append(item['probe_index'])
                    if trial['stage']=='blocked':blocked.append(item['probe_index'])
            elif trial is None:
                trial=recover_trip(task,pending[task],current[r],arms[r,t],item,
                    lambda q:clearance(r,t,q),lambda a,b,g:duration_for(r,t,a,b,g),
                    anchors=1,process_hint=item['process'],
                    clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
            review=None
            if trial['stage']=='static_pass':
                review=schedule_trip(current,trial,pose,distance,
                    waits=allowed_waits(r,current[r]),forecast=forecast,peer_waits=allowed_waits,
                    qualified_air_duration=qualified_air_duration)
            defer=bool(review and review['joint_verified'] and unassigned_park(current[r])
                       and review['report']['makespan_s']>max(p['time_s'][-1]for p in current.values()))
            if not review or not review['joint_verified'] or defer:
                row=dict(stage='early_rejected',task=task,robot=r,tool=t,mode_id=item['mode_id'],
                         reason='compare_active_arms' if defer else 'peer_conflict' if review else trial['stage'],
                         anchors=trial.get('attempts',0))
                log.append(row)
                if on_attempt:on_attempt(row.copy())
                continue
            current=review['paths']
            report=review['report']
            del pending[task]
            method='air_anchor' if local else 'early_connection'
            if local and item['access_seed'].get('distant'):method='distant_air_anchor'
            if item.get('endpoint_retry'):method='endpoint_continuation'
            if item.get('blocked_retry'):method='approach_continuation'
            if 'anchor_q' in item:
                method=('extended_endpoint' if item.get('endpoint_retry') else
                        'extended_approach' if item.get('blocked_retry') else 'extended_air_anchor')
            row=dict(stage='accepted',method=method,task=task,robot=r,tool=t,
                     mode_id=item['mode_id'],anchor=trial['anchor'],samples=trial['samples'],
                     advance_s=review['advance_s'])
            log.append(row)
            if on_accept:
                on_accept(deepcopy(dict(paths=current,pending=sorted(pending),accepted=row,attempts=log,
                    report=report,search_state=dict(projection_cursor=n,entry_left=entry_left,
                                                  endpoint_retries=retries,blocked_retries=blocked,
                                                  frontier=frontier,remote_traces=remote_traces,
                                                  trace_tasks=trace_tasks))))
            if on_attempt:on_attempt(row.copy())
            if not pending:break
        projected.extend(remote_traces)
    def checkpoint(row):
        nonlocal traces
        # Keep live neighbors identical to a resumed run after any insertion.
        traces={k:v for k,v in traces.items() if k[2] in pending}
        if deferred:
            for key in list(deferred):
                if not set(key[1])<=pending.keys():
                    del deferred[key]
        if not on_accept:
            return
        from copy import deepcopy
        state=dict(entry_left=entry_left,searched=sorted(searched),residual=residual,
                   stroke_done=stroke_done,
                   deferred=list(deferred.values()) if deferred else [],
                   entries=[(k,v) for k,v in entries.items() if k[0] in pending],
                   branched=sorted(k for k in branched if k[0] in pending),
                   turn_scores={k:v.tolist() for k,v in turn_scores.items()},
                   static_failures=sorted((k for k in static_failures if k[0] in pending),key=repr),
                   traces=list(traces.values()),
                   projected=[m for m in projected if m['task'] in pending],
                   longer_links={k:v for k,v in longer_links.items() if k in pending},
                   opening_available=opening_search is not None)
        on_accept(deepcopy(dict(paths=current,pending=sorted(pending),
                                accepted=row,attempts=log,report=report,search_state=state)))
    # The initial projection just produced reference strokes. Try changing
    # their entry and clock before starting the per-robot connection loops.
    if (stroke_repair is not None and not stroke_done and pending and max_trials
            and allowed_owners is not None and axis_speeds is not None):
        hints = [dict(task=m['task_id'], robot=m['robot_id'], tool=m['tool_symbol'],
                      process=m['process']) for m in process_modes
                 if m['task_id'] in pending and m['body_self_verified'] and m['current_numeric_pass']]
        batch = stroke_repair(current, pending, [*projected, *hints])
        stroke_done = True
        if batch:
            outcome, selected = batch['schedule'], batch['selected']
            if outcome is None:
                for k, (item, trip) in selected.items():
                    if deferred is not None:
                        remember_conflict(item['robot'], trip)
                    if on_attempt:
                        on_attempt(dict(item, stage='clock_unresolved'))
            else:
                current, report = outcome['paths'], outcome['report']
                for k, (item, trip) in selected.items():
                    del pending[k]
                    row = dict(item, stage='accepted', method='wrist_reservation',
                               group_tasks=list(selected), rounds=outcome['rounds'],
                               offset_cuts=outcome['offset_cuts'])
                    log.append(row)
                    if on_attempt:
                        on_attempt(row.copy())
                checkpoint(row)
    while pending and residual is None:
        pools = local_entry_pools(current,pending,arms,axis_speeds,max_trials,allowed_owners=allowed_owners)
        for item in projected:
            if item['task'] in pools and allowed(item['task'],item['robot']):
                pools[item['task']].insert(0,dict(item))
        def seed_key(task,seed):
            if 'process' in seed:
                return (task,seed['robot'],seed['tool'],seed['mode_id'])
            anchor=current[seed['robot']]['q7'][seed['index']]
            return (task,seed['robot'],seed['tool'],seed['goal'],tuple(seed['q']),tuple(anchor),
                    bool(seed.get('air_ends')))
        for mode in process_modes:
            task,r,t=mode['task_id'],mode['robot_id'],mode['tool_symbol']
            if (task in pools and r in current and (r,t) in arms and
                    mode['body_self_verified'] and mode['current_numeric_pass']):
                pools[task].insert(0,dict(task=task,robot=r,tool=t,mode_id=mode['mode_id'],
                                          process=mode['process'],method=mode.get('method')))
        if entry_budget and max_trials:
            from .joint_entry import joint_entry, entry_groups
            from .pose_ranking import OnlineAirRanker
            def search_group(group,group_index,limit):
                robot=group[0]['robot']
                path=current[robot]
                def record_entry(data):
                    row=dict(stage='entry_search',robot=robot,task=data['task'],
                             tool=tool,query_budget=limit,
                             group=group_index,group_size=len(group),escapes=data['escapes'],
                             calls=data['calls'],joined=data['joined'],closest=data['closest'],
                             ranked=network.ranked,changed=network.changed)
                    if group[0].get('local_turn'):
                        row['learned_entry']=True
                    if data.get('method'):
                        row.update(method=data['method'],donor=data.get('donor'))
                    log.append(row)
                    if on_attempt:
                        on_attempt(row.copy())
                # A shared mount does not imply a shared outlet Jacobian.
                tool=group[0]['tool']
                arm=arms[robot,tool]
                network=OnlineAirRanker()
                gates=()
                if reflection_plane_y_m is not None and limit>=96:
                    from .opposite_entry import opposite_gates
                    gates=opposite_gates(current,curves,group,arms,reflection_plane_y_m)
                hit=(entry_solver or joint_entry)(path,group,arm=arm,weights=network,budget=limit,gates=gates,
                                clearance=lambda q:clearance(robot,tool,q),progress=record_entry,
                                geometry=geometry)
                if hit:
                    entry_left[robot]-=hit['calls']
                    if hit['joined']:
                        proposal=group[hit['mode_index']]
                        bridge=hit['bridge']
                        entries[seed_key(proposal['task'],proposal)]=(path['q7'][bridge['index']],bridge)
                return hit['calls'] if hit else 0

            def attach_entry(proposal):
                key=seed_key(proposal['task'],proposal)
                if key not in entries:
                    return
                origin,bridge=entries[key]
                trajectory=np.asarray(current[proposal['robot']]['q7'])
                positions=np.flatnonzero((trajectory==origin).all(axis=1))
                if len(positions):
                    proposal['bridges']=[dict(bridge,index=int(j)) for j in positions]

            for robot,path in current.items():
                if robot in searched or entry_left[robot]<=0:
                    continue
                if entries:
                    anchors={tuple(q) for q in path['q7']}
                    for key in list(entries):
                        if key[1]==robot and tuple(entries[key][0]) not in anchors:
                            del entries[key]
                modes=[s for pool in pools.values() for s in pool
                       if 'process' in s and s['robot']==robot and seed_key(s['task'],s) not in entries]
                if not modes:
                    continue
                searched.add(robot)
                tool=modes[0]['tool']
                arm=arms[robot,tool]
                if any(not np.array_equal(arm.mount,arms[robot,m['tool']].mount) for m in modes):
                    raise ValueError('Joint entry requires a common physical mount')
                groups=entry_groups(modes)
                remaining=ceil(entry_left[robot]/2) if opening_search else entry_left[robot]
                for group_index,group in enumerate(groups):
                    if remaining<=0:
                        break
                    limit=ceil(remaining/(len(groups)-group_index))
                    remaining-=search_group(group,group_index,limit)
            for pool in pools.values():
                for proposal in pool:
                    if 'process' in proposal:
                        attach_entry(proposal)
        if reflection_plane_y_m is not None and max_trials:
            from .reflected_seeds import reflected_pool
            reflected=reflected_pool(current,curves,pending,arms,centre_y=reflection_plane_y_m)
            for task,rows in reflected.items():
                selected=[]
                for s in rows:
                    if not allowed(task,s['robot']) or seed_key(task,s) in static_failures:
                        continue
                    if any(s['robot']==v['robot'] and s['tool']==v['tool'] and
                           np.linalg.norm(np.subtract(s['q'],v['q']))<.13 for v in selected):
                        continue
                    if clearance(s['robot'],s['tool'],np.asarray(s['q']))>=.001:
                        selected.append(s)
                    if len(selected)>=max(1,max_trials//2):
                        break
                # A blocked direct entry does not invalidate the process posture.
                options=pools[task]
                modes=[v for v in options if 'process' in v]
                ordinary=[v for v in options if 'process' not in v]
                pools[task]=modes+selected+ordinary
        for task,options in pools.items():
            pools[task]=[s for s in options if allowed(task,s['robot']) and seed_key(task,s) not in static_failures]
        estimate=None
        if axis_speeds is not None and allowed_waits is not None:
            from .nearby_strokes import excursion_order
            estimate=excursion_order(current,axis_speeds,allowed_waits)
        if entry_budget and max_trials and estimate is not None:
            from .joint_entry import suggest_relays
            for r,path in current.items():
                suggest_relays(path,[m for pool in pools.values() for m in pool
                                     if m['robot']==r and 'process' in m])
        # Rank proposed entries by estimated added time before full validation.
        entry_order={task:_rank_entries(choices,estimate) for task,choices in pools.items()}
        def try_local_entry(trace,stats):
            # Reserve at least half of the current share for other branches.
            # A later opening search also retains its own share.
            robot=trace['robot']
            limit=entry_left[robot]//(2*len(pending)*(2 if opening_search else 1))
            if not entry_budget or limit<96 or estimate is None:
                return None
            local_modes=continuation_entries([trace],pools,entry_left)
            if not local_modes or estimate(local_modes[0])[0]>0:
                return None
            mode=local_modes[0]
            cost=search_group(local_modes,0,limit)
            stats['entry_calls']=cost
            attach_entry(mode)
            if not mode.get('bridges'):
                return None
            stats['entry_estimate_s']=_rank_entries(local_modes,estimate)[0]['time_estimate_s']
            # A costlier connection remains in the ordinary competition.
            if stats['entry_estimate_s'][0]>0:
                return None
            return mode

        changed = False
        # Compare nearby robot/outlet choices before spending a branch search
        # on the first failed continuation. Reuse its diagnostic on revisit.
        breadth=min(max_trials,2*len(current)) if axis_speeds is not None else 0
        blocked_follow={}
        queued={}
        alternatives={}
        waiting_keys=set()
        first_entries=set()
        def expand(groups):
            from .branch_trace import competing_traces
            for target,group in groups.items():
                for index,hint in competing_traces(pending[target],group,arms,clearance,rank_expansion):
                    record=group[index]
                    branched.add(record['key'])
                    yield index,False,dict(record,task=target,hint=hint)
            groups.clear()
        def rounds():
            for i in range(breadth):
                yield i,False,None
            for i in sorted({j for _,j in blocked_follow}):
                yield i,True,None
            yield from expand(queued)
            for i in range(breadth,max_trials):
                yield i,False,None
            yield from expand(queued)
            yield from expand(alternatives)
        for rank,revisit,resolved in rounds():
            def priority(task):
                return (*_recovery_priority(pools[task],rank,estimate),task)
            for task in ([resolved['task']] if resolved else sorted(pending,key=priority)):
                if rank>=len(pools[task]):
                    continue
                if revisit and (task,rank) not in blocked_follow:
                    continue
                seed = pools[task][rank]
                r,t = seed['robot'],seed['tool']
                outcomes=[]
                def qualify(candidate,deadline=None):
                    waits=tuple(allowed_waits(r,current[r]))
                    trial=candidate
                    if qualified_air_duration and waits and candidate.get('bridge_nodes'):
                        from .solo_timing import retime_solo
                        shorter=retime_solo({r:candidate['trip']},qualified_air_duration)
                        if shorter['changed_edges']:
                            trial=dict(candidate,trip=shorter['paths'][r])
                    review=schedule_trip(current,trial,pose,distance,waits=waits,
                                         forecast=forecast,peer_waits=allowed_waits,
                                         qualified_air_duration=qualified_air_duration)
                    if trial is not candidate and not review['joint_verified']:
                        review=schedule_trip(current,candidate,pose,distance,waits=waits,
                                             forecast=forecast,peer_waits=allowed_waits,
                                             qualified_air_duration=qualified_air_duration)
                    if (deadline is not None and review['joint_verified'] and
                            review['report']['makespan_s']>deadline+1e-8):
                        local['deferred_makespan_s']=review['report']['makespan_s']
                        return False
                    outcomes.append(review)
                    if deferred is not None and not review['joint_verified']:
                        # Keep the shortest checked trip per task group and launch pose.
                        remember_conflict(r,trial['trip'])
                    return review['joint_verified']
                latest=None
                def attempt(proposal, staged=2, anchors=16, deadline=None):
                    def remember(trace):
                        nonlocal latest
                        latest=trace
                        if resolved:
                            trace['entry_pose']=list(resolved['key'][3:])
                        if proposal.get('local_turn'):
                            trace['local_turn']=True
                        traces[trace_key(trace)]=trace
                    return recover_trip(task,pending[task],current[r],arms[r,t],proposal,
                        lambda q:clearance(r,t,q),lambda a,b,g:duration_for(r,t,a,b,g),
                        accept_trip=lambda c:qualify(c,deadline),max_connections=max_connections,
                        anchors=anchors,
                        process_hint=proposal.get('process'),staged_anchors=staged,
                        on_trace=remember,nearby=traces.values(),
                        clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
                def project_from_air():
                    from .route_recovery import reproject_air_seeds
                    for alternative in reproject_air_seeds(current[r],arms[r,t],pending[task],
                            seed,lambda q:clearance(r,t,q)):
                        rebuilt=attempt(alternative,staged=0,anchors=0)
                        if rebuilt['stage']=='static_pass' or (not reuse and rebuilt['stage']=='peer_conflict'):
                            return rebuilt,dict(index=alternative['index'],blend=alternative['blend'],
                                                goal=alternative['goal'])
                    return None,None
                # A park bridge found before the last insertion may now have
                # a shorter alternative inside the same work area.
                opening='process' in seed and (seed.get('method') or '').startswith('opening')
                reuse=False
                if opening and seed.get('bridges'):
                    from scipy.spatial import cKDTree
                    tree=cKDTree(pending[task])
                    reuse=any(e['phase']=='glue' and e['task'] in curves and
                              np.isfinite(tree.query(curves[e['task']],distance_upper_bound=.12)[0]).any()
                              for e in current[r]['events'])
                if resolved:
                    trial,projection=resolved['trial'],None
                else:
                    trial,projection=project_from_air() if reuse else (blocked_follow.pop((task,rank),None),None)
                if trial is None:
                    trial=attempt(seed)
                initial = trial['stage']
                if (resolved is None and not revisit and initial=='follow' and 'process' not in seed and
                        rank<breadth and min(breadth,len(pools[task]))>1):
                    blocked_follow[task,rank]=trial
                    if on_attempt:
                        on_attempt(dict(task=task,robot=r,tool=t,rank=rank,stage='follow_deferred',
                                        blocked_u=trial['feedback'].get('blocked_u')))
                    continue
                approach = None
                branch_status = None
                local=None
                turn=None
                if resolved:
                    initial=resolved['initial']
                    branch_stats=resolved['stats']
                    turn=resolved['turn']
                    approach=resolved['approach']
                    blocked_seed=True
                    branch_status='no_trace'
                    if resolved['hint'] is not None:
                        trial=attempt(dict(resolved['proposal'],process=resolved['hint']))
                        branch_status=trial['stage']
                elif initial in ('follow','connection','refine') and 'process' not in seed:
                    from .approach_seed import approach_seed
                    approach=approach_seed(current[r],arms[r,t],pending[task],seed,
                                           lambda q:clearance(r,t,q),budget=30)
                    proposal=seed
                    if approach['stage']=='candidate':
                        proposal=approach['seed']
                        trial=attempt(proposal)
                    # An exhausted approach budget leaves the original observed
                    # blockage intact. Never treat exhaustion itself as a blockage.
                    # A blocked initial point is local to that arc position. Searching
                    # from the other end does not change dispensing order.
                    blocked_seed=(trial.get('feedback') or {}).get('visited')==0
                    key=(task,r,t,-1)
                    if (blocked_seed and trial['stage']=='follow'
                            and trial['feedback'].get('reason')=='no_local_step'):
                        key=(task,r,t,int(proposal['goal']),*map(float,proposal['q']))
                    if (approach['stage'] in ('candidate','budget') and trial['stage']=='follow'
                            and trial.get('feedback',{}).get('reason')=='no_local_step'
                            and 'blocked_u' in trial['feedback'] and key not in branched
                            and key not in waiting_keys):
                        from .branch_trace import branch_trace,local_trace
                        from .human_turn import human_turn_scores,diagnose_turn
                        if task not in turn_scores:
                            turn_scores[task]=human_turn_scores(pending[task])
                        turn=diagnose_turn(pending[task],trial['feedback'],turn_scores[task])
                        if blocked_seed and rank_expansion is not None and breadth:
                            groups=alternatives if key[:4] in first_entries else queued
                            first_entries.add(key[:4])
                            groups.setdefault(task,{})[rank]=dict(key=key,trial=trial,proposal=proposal,
                                initial=initial,approach=approach,turn=turn,stats={})
                            waiting_keys.add(key)
                            continue
                        branched.add(key)
                        branch_stats={}
                        # At a blocked seed use the turn score only jointly with
                        # local geometry, after all small proposals have failed.
                        branch_status='no_trace'
                        check=lambda q:clearance(r,t,q)
                        if not blocked_seed and turn and turn['adjust_wrist']:
                            # Apply the learned preference only at the blocked edge.
                            # Preserve that stroke if its first entry fails.
                            local={}
                            hint=local_trace(arms[r,t],pending[task],proposal,check,turn,local)
                            local['stage']='no_trace'
                            if hint is not None:
                                trial=attempt(dict(proposal,process=hint,local_turn=True))
                                if trial['stage']=='connection':
                                    # Price the verified local stroke before widening the search.
                                    mode=try_local_entry(traces[r,t,task,'local'],local)
                                    if mode is not None:
                                        deadline=max(p['time_s'][-1] for p in current.values())
                                        joined=attempt(mode,staged=0,anchors=0,deadline=deadline)
                                        if joined['stage']=='static_pass' or 'deferred_makespan_s' not in local:
                                            trial=joined
                                local['stage']=trial['stage']
                                if trial['stage']=='connection' and 'deferred_makespan_s' in local:
                                    local['stage']='time_deferred'
                                branch_status=local['stage']
                        if trial['stage']!='static_pass':
                            hint=branch_trace(arms[r,t],pending[task],proposal,check,
                                              turn=None if blocked_seed else turn,
                                              expand_blocked=blocked_seed,stats=branch_stats,
                                              rank_expansion=rank_expansion,
                                              turn_score=turn['turn_score'] if turn else 0.)
                            if hint is not None:
                                trial=attempt(dict(proposal,process=hint))
                                branch_status=trial['stage']
                wrist_turn = None
                # Locally adjusted traces already have their own entry search.
                # Only revisit the current regular or expanded branch here.
                if trial['stage']=='connection' and latest is not None and not latest.get('local_turn'):
                    from .wrist_turn import closer_wrist_turn
                    alternative=closer_wrist_turn(current[r],latest['process'],arms[r,t])
                    if alternative is not None:
                        wrist_turn,shifted=alternative
                        trial=attempt(dict(robot=r,tool=t,process=shifted),staged=5)
                if trial['stage']=='connection' and opening and not reuse:
                    rebuilt,projection=project_from_air()
                    if rebuilt is not None:
                        trial=rebuilt
                row = dict(task=task,robot=r,tool=t,rank=rank,stage=trial['stage'])
                if projection is not None:
                    row['air_projection']=projection
                if wrist_turn is not None:
                    row['attempted_wrist_turn']=wrist_turn
                if branch_status is not None:
                    row['branch_status']=branch_status
                    row['branch_seed']='approach' if approach['stage']=='candidate' else 'original'
                    row['human_turn']=turn
                    row['seed_expansion_allowed']=blocked_seed
                    row['branch_stats']=branch_stats
                    if blocked_seed:
                        row['goal']=(resolved['proposal'] if resolved else proposal)['goal']
                if approach is not None:
                    row.update(initial_stage=initial,approach_status=approach['stage'],
                               approach_queries=approach['queries'])
                if local is not None:
                    row['local_turn']=local
                if seed.get('local_turn') or (local and local['stage']=='static_pass'):
                    row['method']='learned_local_turn'
                if rank==0 and len(entry_order[task])>1:
                    row['entry_order']=entry_order[task]
                if 'donor' in seed:
                    row['donor']=seed['donor']
                if 'mode_id' in seed:
                    row['mode_id']=seed['mode_id']
                if 'bridge_nodes' in trial:
                    row['bridge_nodes']=trial['bridge_nodes']
                if initial in ('follow','refine') and trial['stage'] in ('follow','refine'):
                    static_failures.add(seed_key(task,seed))
                if 'feedback' in trial:
                    row['reason'] = trial['feedback'].get('reason')
                if outcomes:
                    outcome=outcomes[-1]
                    row['tested_connections']=len(outcomes)
                    row['forecast_count'] = sum(len(v['forecasts']) for v in outcomes)
                    row['rejected_shifts'] = sum(len(v['rejected']) for v in outcomes)
                    row['first_conflicts'] = [v['rejected'][0] for v in outcomes if v['rejected']]
                    if outcome['joint_verified']:
                        if ((outcome.get('launch_offsets') or unassigned_park(current[r])) and not trial.get('group_tasks')
                                and outcome['report']['makespan_s']>max(p['time_s'][-1] for p in current.values())):
                            alternative=_compare_active_insertions(
                                current,task,pending[task],pools[task][:max_trials],arms,clearance,
                                duration_for,pose,distance,allowed_waits,forecast,outcome,max_connections)
                            if alternative:
                                old=outcome['report']['makespan_s']
                                local_rank,local,trial,outcome=alternative
                                row=dict(task=task,robot=local['robot'],tool=local['tool'],rank=local_rank,
                                         delayed_launch_trial=row,delayed_makespan_s=old,
                                         selected_makespan_s=outcome['report']['makespan_s'])
                        row['extended_pauses']=outcome.get('extended_pauses',{})
                        if 'launch_offsets' in outcome:
                            row['launch_offsets']=outcome['launch_offsets']
                        current = outcome['paths']
                        report = outcome['report']
                        if trial.get('bridge_nodes'):
                            direct=shorten_return(current,row['robot'],task,pose,distance,step=.025)
                            if direct:
                                current=direct['paths']
                                report=direct['report']
                                row['saved_return_s']=direct['saved_s']
                            if qualified_air_duration:
                                from .solo_timing import retime_final_excursion
                                faster=retime_final_excursion(current,row['robot'],qualified_air_duration,
                                                             pose,distance)
                                if faster:
                                    current=faster['paths']
                                    report=faster['report']
                                    row['final_excursion']={k:faster[k] for k in ('after','edges','saved_s')}
                        row.update(stage='accepted',advance_s=outcome['advance_s'],
                                   anchor=outcome.get('anchor',trial['anchor']),samples=trial['samples'])
                        if 'terminal_delay_s' in outcome:
                            row['terminal_delay_s']=outcome['terminal_delay_s']
                        if 'peer_shift_s' in outcome:
                            row['peer_shift_s']=outcome['peer_shift_s']
                        committed=trial.get('group_tasks',[task])
                        for k in committed:
                            del pending[k]
                        if len(committed)>1:
                            row['group_tasks']=committed
                        # New dry nodes can connect a second trace in the same
                        # group. Spend only the unused part of this arm's budget.
                        if entry_left[row['robot']]>0:
                            searched.discard(row['robot'])
                        changed = True
                    else:
                        row['stage'] = 'peer_conflict'
                if resolved and changed:
                    # Charge every branch that spent actual work before a sibling
                    # was accepted. It was not rejected by the geometric checks.
                    for group in (queued,alternatives):
                        for j,sibling in group.get(task,{}).items():
                            if not sibling['stats'] or sibling['key'] in branched:
                                continue
                            seed0=sibling['proposal']
                            other=dict(task=task,rank=j,stage='superseded',robot=seed0['robot'],
                                       tool=seed0['tool'],goal=seed0['goal'],
                                       branch_stats=sibling['stats'],human_turn=sibling['turn'])
                            log.append(other)
                            if on_attempt:on_attempt(other.copy())
                log.append(row)
                if row['stage']=='accepted':
                    checkpoint(row)
                if on_attempt:
                    on_attempt(row.copy())
                if changed:
                    break
            if changed:
                break
        if not changed:
            # A local continuation may find a new outlet or wrist branch after
            # the entry pools were built. Give that branch one joint search
            # from the remaining budget before widening the opening search.
            if entry_budget and max_trials:
                attempted={(m['robot'],m['tool'],m['task'],m['mode_id']) for m in projected
                           if m.get('method')=='continuation_entry'}
                extra=[m for m in continuation_entries(traces.values(),pools,entry_left)
                       if (m['robot'],m['tool'],m['task'],m['mode_id']) not in attempted]
                if extra:
                    projected.extend(extra)
                    searched.difference_update(m['robot'] for m in extra)
                    continue
            if opening_search is None or not max_trials:
                # Once the full search stalls, retain coverage even when the
                # only checked insertion lengthens the critical chain. Never
                # restore an older clock after another task has been added.
                for task in sorted(longer_links,key=lambda k:longer_links[k][0]):
                    _,item,trial=longer_links.pop(task)
                    if task not in pending or not allowed(task,item['robot']):continue
                    r=item['robot']
                    path=current[r]
                    anchor=trial['trip']['q7'][0]
                    positions=[i for i,q in enumerate(path['q7']) if np.array_equal(q,anchor)
                               and any(e['phase'] in ('enter','air','exit')
                                       and e['start']<=path['time_s'][i]<=e['end']
                                       for e in path['events'])]
                    if not positions:continue
                    index=min(positions,key=lambda i:abs(i-trial['anchor']))
                    review=schedule_trip(current,dict(trial,anchor=index),pose,distance,
                                         waits=allowed_waits(r,path),peer_waits=allowed_waits,
                                         forecast=forecast,qualified_air_duration=qualified_air_duration)
                    if not review['joint_verified']:continue
                    previous=max(p['time_s'][-1] for p in current.values())
                    current,report=review['paths'],review['report']
                    del pending[task]
                    row=dict(stage='accepted',method='opening_coverage',task=task,robot=r,
                             tool=item['tool'],mode_id=item['mode_id'],anchor=index,
                             samples=trial['samples'],advance_s=review['advance_s'],
                             added_s=report['makespan_s']-previous)
                    log.append(row)
                    checkpoint(row)
                    if on_attempt:on_attempt(row.copy())
                    changed=True
                    break
                if changed:continue
                break
            # Run once on the residual scope. Keep the original assignment
            # until an entire replacement excursion passes all peer checks.
            extra=[]
            for item in opening_search(current,dict(pending)):
                task,r,t=item['task'],item['robot'],item['tool']
                if task not in pending or not allowed(task,r):
                    continue
                # First try short links against the *latest* air trajectory.
                # All remaining modes share the original joint-entry budget.
                if item.get('method','').startswith('opening') and not unassigned_park(current[r]):
                    trial=recover_trip(task,pending[task],current[r],arms[r,t],item,
                        lambda q:clearance(r,t,q),lambda a,b,g:duration_for(r,t,a,b,g),
                        anchors=2,process_hint=item['process'],
                        clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
                    if trial['stage']=='static_pass':
                        review=schedule_trip(current,trial,pose,distance,waits=allowed_waits(r,current[r]),
                                             peer_waits=allowed_waits,forecast=forecast,
                                             qualified_air_duration=qualified_air_duration)
                        if review['joint_verified'] and review['report']['makespan_s']>max(
                                p['time_s'][-1] for p in current.values()):
                            cost=review['report']['makespan_s']
                            if task not in longer_links or cost<longer_links[task][0]:
                                longer_links[task]=(cost,item,trial)
                        elif review['joint_verified']:
                            current,report=review['paths'],review['report']
                            del pending[task]
                            row=dict(stage='accepted',method='opening_direct',task=task,robot=r,tool=t,
                                     mode_id=item['mode_id'],anchor=trial['anchor'],samples=trial['samples'],
                                     advance_s=review['advance_s'])
                            log.append(row)
                            checkpoint(row)
                            if on_attempt:on_attempt(row.copy())
                            if not pending:break
                            continue
                extra.append(item)
            opening_search=None
            extra=[m for m in extra if m['task'] in pending]
            if not extra:
                break
            projected.extend(extra)
            searched.difference_update(m['robot'] for m in extra)
    if pending and max_trials and axis_speeds is not None and allowed_owners is not None:
        from .entry_recovery import residual_trials
        if residual is None:
            residual=dict(wave=0,count=len(pending),queue=[],seen=[],phases=False)
        for row,trial in residual_trials(lambda:current,pending,arms,allowed_owners,axis_speeds,
                                         process_modes,residual,entry_left,clearance,duration_for,
                                         max_trials,on_attempt):
            r,task=row['robot'],row['task']
            row['stage']=trial['stage']
            if trial['stage']=='static_pass':
                outcome=schedule_trip(current,trial,pose,distance,waits=allowed_waits(r,current[r]),
                                      forecast=forecast,peer_waits=allowed_waits,step=.025,
                                      qualified_air_duration=qualified_air_duration)
                if outcome['joint_verified']:
                    current,report=outcome['paths'],outcome['report']
                    del pending[task]
                    row.update(stage='accepted',advance_s=outcome['advance_s'],anchor=trial['anchor'],
                               samples=trial['samples'],bridge_nodes=trial.get('bridge_nodes',0))
                else:
                    row['stage']='peer_conflict'
                    if deferred is not None:remember_conflict(r,trial['trip'])
            elif trial.get('feedback'):
                row.update(reason=trial['feedback'].get('reason'),blocked_u=trial['feedback'].get('blocked_u'))
            log.append(row)
            if row['stage']=='accepted':checkpoint(row)
            if on_attempt:on_attempt(row.copy())
    return dict(paths=current,pending=sorted(pending),attempts=log,report=report,
                human_turn_forwards=len(turn_scores),
                projected_traces=projected)


def continuation_entries(traces,pools,entry_left):
    """Return distinct current-run process branches, never pre-approved entries."""
    from hashlib import sha256
    for_entry=[]
    for trace in traces:
        r,t,k=trace['robot'],trace['tool'],trace['task']
        if k not in pools or entry_left[r]<=0:
            continue
        same=[s for s in pools[k] if s['robot']==r and s['tool']==t and 'process' in s]
        proc=trace['process']
        q=np.asarray(proc['q7'],dtype=float)
        def same_branch(s):
            old=s['process']
            interp=np.column_stack([np.interp(proc['source_u'],old['source_u'],axis)
                                    for axis in np.asarray(old['q7']).T])
            return np.max(np.abs(interp-q))<1e-5
        if any(same_branch(s) for s in same+[
                m for m in for_entry if (m['robot'],m['tool'],m['task'])==(r,t,k)]):
            continue
        digest=sha256(np.column_stack((proc['source_u'],q)).astype('<f8').tobytes()).hexdigest()
        for_entry.append(dict(robot=r,tool=t,task=k,process=proc,method='continuation_entry',
                              mode_id='continuation_'+digest))
        if trace.get('local_turn'):
            for_entry[-1]['local_turn']=True
    return for_entry
