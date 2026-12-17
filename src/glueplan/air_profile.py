"""Clock refinement and geometry-checked valve-off transfers."""
from math import ceil

import numpy as np

from .fleet_export import execution_summary
from .fleet_launch import delayed
from .fleet_repair import _sample_peers, check_peers
from .wait_moves import _overlap


def _split(robot, tool, x, y, dt, arm, limits, air, speed_ok):
    diff = y - x
    if not np.any(diff):
        return None
    n = min(40, max(2, ceil(dt / .20)))
    # At a uniform joint speed, TCP speed can vary along the edge.
    rates = np.array([np.linalg.norm(arm.point_and_jacobian(x + u*diff)[2] @ diff) / air
                      for u in np.linspace(0., 1., 2*n+1)])
    local = np.maximum.reduce([rates[:-1:2], rates[1::2], rates[2::2]])
    proposal = 1.04 * np.maximum(max(abs(diff)/limits), local) / n
    if sum(proposal) >= dt - .003:
        return None
    q = np.linspace(x, y, n+1)
    total = 0.
    clock = []
    for u, v, duration in zip(q, q[1:], proposal):
        while not speed_ok(robot, tool, u, v, duration, air):
            duration *= 1.06
            if duration > dt:
                return None
        total += duration
        if total >= dt - .003:
            return None
        clock.append(float(total))
    return q[1:].tolist(), np.array(clock)


def _changes(paths, arms, limits, air, speed_ok):
    result = {}
    for r, path in paths.items():
        times = path['time_s']
        nodes = {s:i for i,s in enumerate(times)}
        q = np.asarray(path['q7'], dtype=float)
        result[r] = {}
        for event in path['events']:
            if event['phase'] not in ('air', 'exit', 'enter'):
                continue
            tool = event['tool']
            for j in range(nodes[event['start']], nodes[event['end']]):
                dt = times[j+1] - times[j]
                if dt < .3:
                    continue
                cut = _split(r, tool, q[j], q[j+1], dt, arms[r,tool], limits, air, speed_ok)
                if cut:
                    result[r][j] = cut
    return result


def _rebuild(path, changes, start, stop, weight=1.):
    times = path['time_s']
    clock = [0.]
    q = [path['q7'][0]]
    mapping = {0.:0.}
    for i, end in enumerate(times[1:]):
        span = end - times[i]
        if i in changes and times[i] >= start and end <= stop:
            nodes, offsets = changes[i]
            q.extend(nodes)
            scale = weight + (1-weight)*span/offsets[-1]
            base = clock[-1]
            clock.extend(base + float(s) for s in offsets*scale)
        else:
            q.append(path['q7'][i+1])
            clock.append(clock[-1] + span)
        mapping[end] = clock[-1]
    events = [dict(e, start=mapping[e['start']], end=mapping[e['end']]) for e in path['events']]
    return dict(path, time_s=clock, q7=q, events=events)


def _available(path):
    e = path['events'][0]
    if (e['phase']=='wait' and e.get('task') is None and e['end']==path['time_s'][1]
            and np.array_equal(path['q7'][0], path['q7'][1])):
        return max(0., e['end'] - .005)
    return 0.


def _align(paths, changes, gate, weight):
    pre = {r:_rebuild(p, changes[r], 0., gate, weight) for r,p in paths.items()}
    gains = {r:p['time_s'][-1]-pre[r]['time_s'][-1] for r,p in paths.items()}
    advance = min(_available(pre[r])+gains[r] for r in pre)
    for r,p in pre.items():
        delta = gains[r] - advance
        if delta >= 0:
            pre[r] = delayed(p, delta)
        else:
            # Only consume leading discretionary wait, keeping the park node.
            p['time_s'] = [0.] + [v+delta for v in p['time_s'][1:]]
            for i,e in enumerate(p['events']):
                if i:
                    e['start'] += delta
                e['end'] += delta
    return pre, advance


def _home_orders(base, paths):
    """Prioritize a closed suffix whose duration fits the former launch wait."""
    from .window_schedule import _slice, _join
    choices = []
    for r,p in base.items():
        times,events = p['time_s'],p['events']
        park = tuple(p['q7'][0])
        if tuple(p['q7'][-1]) != park:
            continue
        start = events[0]['end'] if _available(p) else 0.
        dry = ('air','enter','exit')
        if events[int(start>0.)]['phase'] not in dry or events[-1]['phase'] not in dry:
            continue
        nodes = {t for t,q in zip(times,p['q7']) if tuple(q)==park}
        for i,e in enumerate(events):
            cut = e['start']
            if cut<=start or cut not in nodes or e['phase'] not in dry or events[i-1]['phase'] not in dry:
                continue
            left,right = events[:i],events[i:]
            if not all(any(x['phase']=='glue' for x in side) for side in (left,right)):
                continue
            if {x['task'] for x in left if x['phase']=='glue'} & {x['task'] for x in right if x['phase']=='glue'}:
                continue
            choices.append((abs(times[-1]-cut-_available(paths[r])),r,start,cut))
    for _,r,start,cut in sorted(choices):
        p = base[r]
        front = _slice(p,cut,p['time_s'][-1])
        back = _slice(p,start,cut)
        last = next(x['task'] for x in reversed(back['events']) if x['phase']=='glue')
        for x in reversed(back['events']):
            if x['phase'] not in dry:
                break
            x.update(phase='exit',task=last)
        parts = [_slice(p,0.,start)] if start else []
        yield {**base,r:_join(parts+[front,back])},dict(robot=r,cut_s=cut,
            promoted=[e['task'] for e in front['events'] if e['phase']=='glue'])


def relaunch(fleet, pose, distance, *, step_s, forecast=None, limit=3000):
    """Reopen start order after air compression when no joint window exists."""
    from .fleet_launch import reserve_chains
    from .fleet_repair import _extend_pause
    paths = fleet['paths']
    if (limit <= 0 or fleet.get('pending') or not fleet['report']['passed']
            or len(paths)<2 or _overlap(p['events'] for p in paths.values())):
        return fleet
    base = {}
    for r,p in paths.items():
        if not any(e['phase']=='glue' for e in p['events']):
            return fleet
        trim = max(0., _available(p)-.025)
        base[r] = _extend_pause(p,0,-trim) if trim else p
    end = fleet['report']['makespan_s']
    if max(p['time_s'][-1] for p in base.values()) >= end-1.e-6:
        return fleet
    from itertools import chain, islice
    from .launch_alignment import align_launches
    lower = max(p['time_s'][-1] for p in base.values())
    best, finish, tested = None, end, 0
    for variant,move in chain(islice(_home_orders(base,paths),4),[(base,None)]):
        budget = limit-tested if move is None else min(limit-tested,limit//8)
        if not budget:
            continue
        result = reserve_chains(dict(paths=variant,source_selections=[],pending_connections=[]),
                                pose,distance,step_s=min(step_s,2.),max_trials=budget,
                                finish_limit_s=finish-1.e-6,forecast=forecast)
        tested += result['trials']
        if not result['joint_verified']:
            continue
        proof = check_peers(result['paths'],pose,distance,step=.025)
        if not proof['passed']:
            continue
        best = (result,proof,move)
        finish = proof['makespan_s']
        if finish<=lower+1.e-6:
            break
    if best is None:
        return fleet
    result,proof,move = best
    trial = result['paths']
    update = dict(saved_s=end-finish,delays_s=result['starts'],rotation=move,
                  trials=tested,excluded=result['excluded'])
    if move:
        aligned = align_launches(dict(paths=trial,report=proof),pose,distance,
                                 forecast or (lambda *_:None),limit=12)
        if aligned['report']['makespan_s']<=finish+1.e-7:
            trial,proof = aligned['paths'],aligned['report']
            update['alignment'] = aligned.get('launch_alignment')
    return dict(fleet,paths=trial,report=proof,relaunch=update,**execution_summary(trial))


def reserve_compressed(fleet, duration, pose, distance, *, step_s, forecast, limit=3000):
    """Retain each arm's sequence, recompute air clocks, then reserve them together."""
    from .fleet_launch import reserve_chains
    from .fleet_repair import _extend_pause
    from .launch_alignment import _launch_wait, align_launches
    from .solo_timing import retime_solo
    from .window_extension import align_intervals
    paths = fleet['paths']
    if limit<=0 or fleet.get('pending') or not fleet['report']['passed'] or len(paths)<2:
        return fleet
    base, savings = {}, {}
    for r,p in paths.items():
        if not any(e['phase']=='glue' for e in p['events']):
            return fleet
        p = _launch_wait(p)
        trim = max(0., _available(p)-.025)
        if trim:
            p = _extend_pause(p,0,-trim)
        update = retime_solo({r:p},duration)
        base[r] = update['paths'][r]
        savings[r] = update['saved_s']
    end = fleet['report']['makespan_s']
    if not any(savings.values()) or max(p['time_s'][-1] for p in base.values())>=end-1.e-6:
        return fleet
    result = reserve_chains(dict(paths=base,source_selections=[],pending_connections=[]),
                            pose,distance,step_s=min(step_s,2.),max_trials=limit,
                            finish_limit_s=end-1.e-6,forecast=forecast)
    if not result['joint_verified']:
        return fleet
    proof = check_peers(result['paths'],pose,distance,step=.025)
    if not proof['passed']:
        return fleet
    aligned = align_launches(dict(paths=result['paths'],report=proof),pose,distance,
                             forecast,limit=24)
    final = align_intervals(aligned,pose,distance)
    if final['report']['makespan_s']>=end-1.e-6:
        return fleet
    trace = dict(air_saved_s=savings,delays_s=result['starts'],trials=result['trials'],
                 alignment=aligned.get('launch_alignment'),intervals=final.get('interval_updates',[]),
                 saved_s=end-final['report']['makespan_s'])
    return dict(fleet,paths=final['paths'],report=final['report'],compressed_reservation=trace,
                **execution_summary(final['paths']))


def refine(fleet, arms, rail, joints, air, speed_ok, pose, distance):
    """Keep the input clock unless speed, all pairs and overlap pass together."""
    paths = fleet['paths']
    if fleet.get('pending') or not fleet['report']['passed'] or len(paths)<2:
        return fleet
    shared = _overlap(p['events'] for p in paths.values())
    if not shared and not all(any(e['phase']=='glue' for e in p['events'])
                              for p in paths.values()):
        return fleet
    changes = _changes(paths, arms, np.r_[rail,joints], air, speed_ok)
    if not any(changes.values()):
        return fleet
    first, last = (shared[0][0], shared[-1][1]) if shared else (0., 0.)
    history = []
    for weight in (1., .8, .6, .4, .2):
        begin = last
        for _ in range(4):
            # Without a common window, vary the suffix itself. Keep the
            # original launch waits and freeze earlier conflicts in place.
            mid = {r:_rebuild(p, changes[r], begin, np.inf, 1. if shared else weight)
                   for r,p in paths.items()}
            trial, gain = _align(mid, changes, first, weight) if shared else (mid, 0.)
            end = max(p['time_s'][-1] for p in trial.values())
            if end >= fleet['report']['makespan_s'] - 1.e-6:
                break
            proof = _sample_peers(trial, pose, distance, .007, np.arange(0,end,.2))
            if proof['passed']:
                proof = check_peers(trial, pose, distance, step=.025)
            if proof['passed']:
                result = execution_summary(trial)
                if result['execution_metrics']['simultaneous_all_s'] + 1.e-7 < sum(b-a for a,b in shared):
                    break
                report = dict(prefix_advance_s=gain, tail_start_s=begin, rejected=history,
                              saved_s=fleet['report']['makespan_s']-end)
                return dict(fleet, paths=trial, report=proof, air_profile=report, **result)
            history.append(proof)
            # Defer the start of suffix compression beyond this conflict.
            boundary = float(proof['time_s']) + gain
            if boundary <= begin:
                break
            begin = boundary
    return fleet


def _return_options(path, robot, arms, limits, air):
    """Rank possible start points for a synchronized carriage and arm return."""
    times=path['time_s']
    last=path['events'][-1]
    if last['phase'] not in ('exit','air') or not last['tool'] or not any(e['phase']=='glue' for e in path['events']):
        return
    if tuple(path['q7'][0])!=tuple(path['q7'][-1]):
        return
    start=last['start']
    for e in reversed(path['events'][:-1]):
        if e['phase'] not in ('exit','air') or e['tool']!=last['tool'] or e['task']!=last['task']:
            break
        start=e['start']
    arm=arms[robot,last['tool']]
    goal=np.asarray(path['q7'][-1],float)
    options=[]
    first=times.index(start)
    for j in np.unique(np.linspace(first,len(times)-2,min(80,len(times)-1-first),dtype=int)):
        x=np.asarray(path['q7'][j],float)
        span=times[-1]-times[j]
        diff=goal-x
        lower=max(abs(diff)/limits)
        if span<=lower+.005 or lower==0:
            continue
        rates=[np.linalg.norm(arm.point_and_jacobian(x+u*diff)[2]@diff)/air
               for u in np.linspace(0.,1.,9)]
        cost=np.mean(np.maximum(lower,np.maximum(rates[:-1],rates[1:])))
        options.append((span-cost,int(j)))
    # Give distinct parts of the withdrawal a chance before adjacent knots.
    used=[]
    for score,j in sorted(options,reverse=True):
        if any(abs(times[j]-t)<.20 for t in used):
            continue
        used.append(times[j])
        yield j


def _return_path(p,i,points,clock):
    from .insertions import _check_clock
    start=p['time_s'][i]
    events=[]
    for e in p['events']:
        if e['start']>=start:
            break
        events.append(dict(e,end=min(e['end'],start)))
    events.append(dict(p['events'][-1],start=start,end=start+float(clock[-1])))
    out=dict(p,time_s=p['time_s'][:i+1]+(start+clock).tolist(),
             q7=p['q7'][:i+1]+points,events=events)
    _check_clock(out)
    return out


def _dry_gap(r,tool,x,points,clock,clearance):
    gap=float('inf')
    samples=0
    for a,b,dt in zip([x]+points,points,np.diff(np.r_[0.,clock])):
        dq=abs(np.subtract(b,a))
        n=ceil(max(2,dt/.025,dq[0]/.004,max(dq[1:])/.01))
        for q in np.linspace(a,b,n+1):
            d=clearance(r,tool,q)
            samples+=1
            if not d>=.001:
                gap=-1.
                break
            gap=min(gap,d)
        if gap<.001:
            break
    return gap,samples


def coordinate_return(fleet,arms,rail,joints,air,speed_ok,clearance,pose,distance,*,limit,progress=None):
    """After the last bead, move the carriage during withdrawal when admissible."""
    if not limit or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    from .fleet_repair import _grid
    paths=dict(fleet['paths'])
    limits=np.r_[rail,joints]
    before=max(p['time_s'][-1] for p in paths.values())
    changes=[]
    for r in sorted(paths,key=lambda k:-paths[k]['time_s'][-1]):
        p=paths[r]
        end=p['time_s'][-1]
        if end<max(q['time_s'][-1] for q in paths.values())-1e-8:
            break
        tool=p['events'][-1]['tool']
        for trial,i in enumerate(_return_options(p,r,arms,limits,air),1):
            if trial>limit:
                break
            start=p['time_s'][i]
            x,y=np.asarray(p['q7'][i],float),np.asarray(p['q7'][-1],float)
            if any(not clearance(r,tool,x+v*(y-x))>=.001 for v in (.5,.1,.9,.25,.75)):
                continue
            split=_split(r,tool,x,y,end-start,arms[r,tool],limits,air,speed_ok)
            if not split:
                continue
            points,clock=split
            new=_return_path(p,i,points,clock)
            test={**paths,r:new}
            if not _sample_peers(test,pose,distance,.007,np.arange(start,end,.08))['passed']:
                continue
            gap,samples=_dry_gap(r,tool,x,points,clock,clearance)
            if gap<.001:
                continue
            grid=(u for u in _grid(test,.005) if start<=u<=end)
            if not _sample_peers(test,pose,distance,.007,grid,dense=True)['passed']:
                continue
            changes.append(dict(robot=r,start_s=start,trial=trial,samples=samples,
                static_lower_bound_m=gap,saved_s=end-new['time_s'][-1],
                saved_m=float(sum(abs(np.diff(np.asarray(p['q7'])[i:,0])))-abs(y[0]-x[0]))))
            paths=test
            if progress:
                progress(dict(stage='fleet_joint_return',robot_id=r,message=f'{r} 关胶后联合回位候选',**changes[-1]))
            break
    if not changes or max(p['time_s'][-1] for p in paths.values())>=before-1e-8:
        return fleet
    proof=check_peers(paths,pose,distance,step=.005)
    if not proof['passed']:
        return fleet
    return dict(fleet,paths=paths,report=proof,coordinated_returns=changes,**execution_summary(paths))


def _dry_options(path, limits):
    """Diverse chord endpoints in elapsed time, with rail reversal as a tie-breaker."""
    t=np.asarray(path['time_s'])
    q=np.asarray(path['q7'])
    index={v:i for i,v in enumerate(t)}
    travel=np.r_[0.,np.abs(np.diff(q[:,0])).cumsum()]
    pools=[]
    for k,e in enumerate(path['events']):
        if e['phase'] not in ('air','enter','exit') or not e['tool']:
            continue
        a,b=index[e['start']],index[e['end']]
        if b<=a+1 or t[b]-t[a]<=.25:
            continue
        knots=np.linspace(t[a],t[b],min(40,b-a+1))
        ix=np.searchsorted(t,knots)
        nodes=np.unique(np.clip(np.r_[a,ix-1,ix,b],a,b))
        u,v=np.triu_indices(len(nodes),1)
        i,j=nodes[u],nodes[v]
        gain=t[j]-t[i]-np.max(np.abs(q[j]-q[i])/limits,axis=1)
        rail=travel[j]-travel[i]-np.abs(q[j,0]-q[i,0])
        keep=np.flatnonzero((gain>.25)&(j>i+1))
        value=gain+rail*.25/limits[0]
        chosen=[]
        for w in keep[np.argsort(-value[keep],kind='stable')]:
            x,y=t[i[w]],t[j[w]]
            if any(abs(x-m)+abs(y-n)<.11*(t[b]-t[a]) for m,n in chosen):
                continue
            pools.append((len(chosen),-float(value[w]),k,int(i[w]),int(j[w]),float(gain[w])))
            chosen.append((x,y))
    return sorted(pools)


def _transfer_pool(robot, path, limits, duration, clearance, limit):
    """Spend the expensive geometry budget on distinct, time-saving connections."""
    from .park_links import checked_chord
    q=np.asarray(path['q7'])
    t=path['time_s']
    candidates={}
    calls=0
    for _,_,k,i,j,bound in _dry_options(path,limits)[:6*limit]:
        previous=candidates.get(k)
        if previous and bound<=previous['saved_s']:
            continue
        tool=path['events'][k]['tool']
        x,y=q[i],q[j]
        if any(not clearance(robot,tool,x+f*(y-x))>=.001 for f in (.5,.25,.75,.1,.9)):
            continue
        span=t[j]-t[i]
        dt=duration(robot,tool,x,y,span)
        saved=span-dt
        if saved<=.12 or (previous and saved<=previous['saved_s']+1.e-7):
            continue
        calls+=1
        proof=checked_chord(tool,x,y,lambda *args:dt,lambda u,z:clearance(robot,u,z),span)
        if proof:
            candidates[k]=dict(robot=robot,tool=tool,i=i,j=j,start_s=t[i],end_s=t[j],saved_s=saved,
                               static_lower_bound_m=proof[1],samples=proof[2])
        if calls>=limit:
            break
    return sorted(candidates.values(),key=lambda row:-row['i'])


def shorten_transfers(fleet,arms,rail,joints,air,speed_ok,clearance,pose,distance,*,limit,progress=None):
    """Re-evaluate bookings after each arm. Preserve all-arm dispensing overlap."""
    from .launch_alignment import overlap
    from .park_links import _splice
    from .solo_timing import air_duration
    paths=fleet['paths']
    if limit<=0 or fleet.get('pending') or not fleet['report']['passed'] or len(paths)<2:
        return fleet
    duration=air_duration(arms,rail,joints,air,speed_ok,min_edge_s=.005)
    baseline=max(p['time_s'][-1] for p in paths.values())
    last=overlap(paths)[0]
    versions=[]
    for r in sorted(paths,key=lambda r:-paths[r]['time_s'][-1]):
        if not any(e['phase']=='glue' for e in paths[r]['events']):
            continue
        if progress:
            progress(dict(stage='fleet_dry_transfers',robot_id=r,count=len(versions),
                          message='检查关胶转场与已预约的协同作业时段'))
        # Applying changes from the end keeps all earlier node indices valid.
        for move in _transfer_pool(r,paths[r],np.r_[rail,joints],duration,clearance,limit):
            trial={**paths,r:_splice(paths[r],move['i'],move['j'],move['saved_s'])}
            full=overlap(trial)[0]
            if full<last:
                continue
            stop=max(p['time_s'][-1] for p in trial.values())
            grid=np.arange(move['start_s'],stop,.025)
            if not _sample_peers(trial,pose,distance,.007,grid,dense=True)['passed']:
                continue
            paths,last=trial,full
            versions.append((paths,move))
    # A sparse pass only screens alternatives. Check every knot and the entire
    # joint clock before accepting any change, including parked intervals.
    while versions:
        paths=versions[-1][0]
        if max(v['time_s'][-1] for v in paths.values())>=baseline-1.e-6:
            break
        report=check_peers(paths,pose,distance,step=.005)
        if report['passed']:
            if progress:
                progress(dict(stage='fleet_dry_transfers',count=len(versions),
                              saved_s=baseline-report['makespan_s'],message='关胶转场完成共同时间表复核'))
            return dict(fleet,paths=paths,report=report,dry_transfers=[row for _,row in versions],
                        **execution_summary(paths))
        versions.pop()
    return fleet


def _rail_excursions(path):
    """Maximal same-outlet transfers. Keep every glue knot and switch fixed."""
    index = {t:i for i,t in enumerate(path['time_s'])}
    rail = np.array([q[0] for q in path['q7']])
    block = []
    def candidates():
        if not block:
            return
        a = index[block[0]['start']]
        b = index[block[-1]['end']]
        low,high = sorted((rail[a],rail[b]))
        for sign,bound in ((1.,high),(-1.,-low)):
            # Each outside run has its own clearance and can fail independently.
            outside = np.flatnonzero(sign*rail[a:b+1] > bound)
            for run in np.split(outside, np.flatnonzero(np.diff(outside)>1)+1):
                if not len(run):
                    continue
                i,j = a+int(run[0])-1, a+int(run[-1])+1
                original = rail[i:j+1]
                projected = np.maximum(0., sign*original-bound)
                gain = np.abs(np.diff(original)).sum()-np.abs(np.diff(original-sign*projected)).sum()
                if gain > 1.e-6:
                    yield float(gain),i,j,block[0]['tool'],sign
    for event in path['events']:
        # Free waits may move together with their adjacent dry knots.
        free = event['phase']=='wait' and event.get('task') is None
        dry = bool(event['tool']) and (free or event['phase'] in ('air','enter','exit'))
        if block and (not dry or block[-1]['tool']!=event['tool']):
            yield from candidates()
            block = []
        if dry:
            block.append(event)
    yield from candidates()


def trim_rail_excursions(fleet,air,speed_ok,clearance,pose,distance,*,limit,progress=None):
    """Contract dry rail reversals at fixed arm angles and dispensing times."""
    from .fleet_repair import _grid
    if limit<=0 or fleet.get('pending') or not fleet['report']['passed']:
        return fleet
    paths = fleet['paths']
    options = sorted(((r,*item) for r,p in paths.items() for item in _rail_excursions(p)),
                     key=lambda x:-x[1])
    changes = []
    trials = 0
    for r,_,i,j,tool,sign in options:
        if trials>=limit:
            break
        p = paths[r]
        ts = p['time_s']
        original = np.array(p['q7'][i:j+1],float)
        # Neighbouring turns can share an edge. Recompute the local cap
        # after the preceding change instead of using the stale block bounds.
        signed = sign*original[:,0]
        bound = max(signed[0],signed[-1])
        reversal = signed.max()-bound
        if reversal <= 0.:
            continue
        clock = np.asarray(ts[i:j+1])-ts[i]
        for fraction in (1.,.5,.25):
            if trials>=limit:
                break
            trials+=1
            q = original.copy()
            q[:,0] = sign*np.minimum(sign*q[:,0],bound+(1.-fraction)*reversal)
            saved = np.abs(np.diff(original[:,0])).sum()-np.abs(np.diff(q[:,0])).sum()
            if saved<=1.e-6:
                continue
            moving = np.any(q[1:]!=q[:-1],axis=1)
            # Do not turn an air event into an unmarked stationary interval.
            if np.any(~moving & np.any(original[1:]!=original[:-1],axis=1)):
                continue
            if any(not speed_ok(r,tool,q[k],q[k+1],clock[k+1]-clock[k],air)
                   for k in np.flatnonzero(moving)):
                continue
            if any(not clearance(r,tool,x)>=.001 for x in q[1:-1]):
                continue
            test = dict(paths)
            test[r] = dict(p,q7=p['q7'][:i]+q.tolist()+p['q7'][j+1:])
            if not _sample_peers(test,pose,distance,.007,np.arange(ts[i],ts[j],.1))['passed']:
                continue
            gap,count = _dry_gap(r,tool,q[0],q[1:].tolist(),clock[1:],clearance)
            if gap<.001:
                continue
            grid = (t for t in _grid(test,.005) if ts[i]<=t<=ts[j])
            if not _sample_peers(test,pose,distance,.007,grid,dense=True)['passed']:
                continue
            paths = test
            changes.append(dict(robot=r,tool=tool,start_s=ts[i],end_s=ts[j],
                                rail_saved_m=float(saved),static_lower_bound_m=gap,samples=count))
            break
    if not changes:
        return fleet
    proof = check_peers(paths,pose,distance,step=.005)
    if not proof['passed']:
        return fleet
    if progress:
        progress(dict(stage='fleet_rail_trim',trials=trials,count=len(changes),
                      saved_m=sum(x['rail_saved_m'] for x in changes),
                      message='缩短关胶折返并复核共同时间表'))
    return dict(fleet,paths=paths,report=proof,rail_trims=changes,**execution_summary(paths))
