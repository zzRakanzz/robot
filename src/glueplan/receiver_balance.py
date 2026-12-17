"""Reassign complete beads using the receiver's own reachable dry poses."""
import numpy as np
from .fleet_repair import bypass_stroke, check_peers, _sample_peers
from .fleet_export import execution_summary
from .launch_alignment import overlap
from .route_recovery import local_entry_pools, recover_trip
from .insertions import insert_trip
from .window_extension import _clock


def _opportunities(paths, curves, arms, centre_y, speeds, *, flexible=False):
    # Remove time from a loaded chain only if another arm has slack.
    # The processed point's X never restricts ownership. Rail limits are
    # applied to the carriage by local_entry_pools and recover_trip.
    from .align_glue import intersections
    protected=[] if flexible else list(intersections(paths))
    ends = {r:p['time_s'][-1] for r,p in paths.items()}
    for donor in sorted(paths,key=ends.get,reverse=True):
        if flexible and ends[donor]<max(ends.values()):break
        strokes = {e['task']:e for e in paths[donor]['events'] if e['phase']=='glue'}
        if not strokes:
            continue
        for receiver in sorted(paths,key=ends.get):
            if ends[receiver]>=ends[donor]:
                continue
            target = next((a for (r,_),a in arms.items() if r==receiver),None)
            if target is None:
                continue
            # Start with an approved assignment. Moving to the same bank
            # preserves its opposite-side constraint, including mixed beads.
            side = target.base_zero[1,3]-centre_y
            jobs = {k:curves[k] for k,e in strokes.items()
                    if (arms[donor,e['tool']].base_zero[1,3]-centre_y)*side>0}
            if not jobs:
                continue
            seeds = local_entry_pools({receiver:paths[receiver]},jobs,arms,speeds,6)
            def cost(k):
                e=strokes[k]
                duration=e['end']-e['start']
                best=seeds[k][0]
                start=paths[receiver]['time_s'][best['index']]
                # The old dispensing duration is a lower bound on the new
                # excursion. Prefer gaps before the next joint reservation.
                busy=any(start<b and start+duration>a for a,b in protected)
                return busy,min(s['score'] for s in seeds[k])/(duration+.5)
            for k in sorted((k for k in jobs if seeds[k]),key=cost):
                yield donor,receiver,k,seeds[k]


def _retain_dwell(trip, seconds):
    """Never obtain a timing gain by shortening the original dispensing time."""
    bead, = (e for e in trip['events'] if e['phase']=='glue')
    a,b = bead['start'],bead['end']
    if b-a>=seconds:
        return trip
    extra = seconds-(b-a)
    return _clock(trip,{t:t+extra*min(1.,max(0.,(t-a)/(b-a))) for t in trip['time_s']})


def _placements(path, trip, anchor):
    """Keep later reservations fixed by spending adjacent free waits first."""
    when=path['time_s'][anchor]
    waits=[i for i,e in enumerate(path['events']) if e['phase']=='wait' and e.get('task') is None]
    prior=next((path['events'][j] for j in reversed(waits) if path['events'][j]['end']<=when),None)
    after=any(path['events'][j]['start']>=when for j in waits)
    advance=min(trip['time_s'][-1],prior['end']-prior['start']) if prior else 0.
    if advance or after:
        for value in dict.fromkeys((0.,advance,.5*advance,.25*advance,.75*advance)):
            if value or after:
                yield insert_trip(path,trip,anchor,waits=waits,advance_s=value),value
    yield insert_trip(path,trip,anchor),0.


def _visits(path,anchor):
    """An unchanged excursion can use any dry visit to exactly the same axes."""
    yield anchor
    target=tuple(path['q7'][anchor])
    for i,q in enumerate(path['q7']):
        if i==anchor or tuple(q)!=target:
            continue
        t=path['time_s'][i]
        if any(e['phase'] in ('air','exit','enter') and e['start']<=t<=e['end']
               for e in path['events']):
            yield i


def _review(paths, donor, receiver, task, skip, recovery, pose, distance):
    bead, = (e for e in paths[donor]['events'] if e['phase']=='glue' and e['task']==task)
    trip = _retain_dwell(recovery['trip'],bead['end']-bead['start'])
    old = sorted((p['time_s'][-1] for p in paths.values()),reverse=True)
    original=overlap(paths)[0]
    proposals=[]
    path=paths[receiver]
    for anchor in _visits(path,recovery['anchor']):
        for leg,advance in _placements(path,trip,anchor):
            changed = {**paths,donor:skip['path'],receiver:leg}
            new = sorted((p['time_s'][-1] for p in changed.values()),reverse=True)
            if new>=old:
                continue
            full,pairs=overlap(changed)
            if full+1e-8>=original:
                proposals.append(((new,-full,-pairs),anchor,advance,changed))
    witnesses=[]
    for (new,_,_),anchor,advance,changed in sorted(proposals,key=lambda x:x[0]):
        probe=_sample_peers(changed,pose,distance,.007,witnesses+list(np.arange(0,new[0],.15)))
        proof=check_peers(changed,pose,distance,step=.005) if probe['passed'] else probe
        if not proof['passed']:
            if receiver not in proof['pair']:
                return None
            witnesses.append(proof['time_s'])
            continue
        added=changed[receiver]['time_s'][-1]-paths[receiver]['time_s'][-1]
        return changed,proof,dict(task=task,source=donor,robot=receiver,tool=trip['events'][1]['tool'],
            removed_s=skip['saved_s'],added_s=trip['time_s'][-1],saved_s=old[0]-new[0],
            advance_s=advance,wait_used_s=max(0.,trip['time_s'][-1]-added),
            anchor_s=path['time_s'][anchor],original_anchor_s=path['time_s'][recovery['anchor']],
            source_clearance_m=skip['min_bound_m'],receiver_samples=recovery['samples'])
    return None


def _dry_windows(path,trip):
    """Seek an alternative visit on a dry leg separated by an optional wait."""
    t=path['time_s']
    q=np.asarray(path['q7'])
    events=path['events']
    tool=trip['events'][0]['tool']
    target=np.asarray(trip['q7'][0])
    for n in range(1,len(events)-1):
        left,pause,right=events[n-1:n+2]
        if (pause['phase']!='wait' or pause.get('task') is not None
                or any(e['phase']!='air' or e['tool']!=tool for e in (left,right))):
            continue
        a,b,c,d=(t.index(u) for u in (left['start'],pause['start'],pause['end'],right['end']))
        if (b-a<2 or d-c<2 or t[d]-t[a]<=trip['time_s'][-1]
                or not np.all(q[b:c+1]==q[b])):
            continue
        # Cut across a carriage detour between two process regions.
        i=a+int(np.argmax(abs(np.diff(q[a:b+1,0]))))
        j=c+int(np.argmax(abs(np.diff(q[c:d+1,0]))))
        travel=np.sum(abs(np.diff(q[i:d+1,0])))
        if i<=a or j<=c or travel<=abs(q[d,0]-q[i,0])+.001:
            continue
        h=a+int(np.argmin(np.linalg.norm(q[a:i+1]-target,axis=1)))
        yield n,a,h,i,j


def _idle_slots(p,trip,speeds):
    q,t=p['q7'],p['time_s']
    events=p['events']
    options=[]
    for j,e in enumerate(events):
        if e['phase']!='wait' or e.get('task') is not None:continue
        slack=e['end']-e['start']
        if slack<=trip['time_s'][-1]:continue
        indices=set()
        for leg in reversed(events[:j]):
            if leg['phase'] not in ('air','enter','exit'):break
            indices.update(range(t.index(leg['start']),1+t.index(leg['end'])))
        if not indices:continue
        def key(i):
            return max(np.abs(np.subtract(q[i],trip['q7'][0]))/speeds)
        for i in sorted(indices,key=lambda k:(key(k),k))[:4]:
            if 2*key(i)+trip['time_s'][-1]<slack:
                options.append((key(i),j,i,slack))
    for _,j,i,slack in sorted(options)[:4]:
        yield j,i,slack


def _wrap_trip(trip,x,budget,dry,clear):
    from .park_links import checked_chord
    y=trip['q7'][0]
    if tuple(x)==tuple(y):return trip,[]
    parts=trip['events'];ts=trip['time_s']
    sec=budget-ts[-1]
    entry=checked_chord(parts[0]['tool'],x,y,dry,clear,sec)
    if not entry:return None,[]
    exit=checked_chord(parts[-1]['tool'],y,x,dry,clear,sec-entry[0])
    if not exit:return None,[]
    t=[0.]+[v+entry[0] for v in ts]+[ts[-1]+entry[0]+exit[0]]
    ev=[dict(z,start=z['start']+entry[0],end=z['end']+entry[0]) for z in parts]
    ev[0]['start']=0.
    ev[-1]['end']=t[-1]
    return dict(q7=[x]+trip['q7']+[x],time_s=t,events=ev),[entry,exit]

def _window_legs(path,trip,dry,clearance):
    """Replace a rail reversal by a checked dry chord. Keep the next reservation."""
    from .park_links import checked_chord
    from .insertions import _check_clock
    from .window_schedule import hold_at_node
    from .fleet_repair import _extend_pause
    t,q,events=path['time_s'],path['q7'],path['events']
    tool=trip['events'][0]['tool']
    for n,a,h,i,j in _dry_windows(path,trip):
        extra,checks=_wrap_trip(trip,q[h],t[j]-t[i],dry,clearance)
        if not extra:
            continue
        seconds=extra['time_s'][-1]
        link=checked_chord(tool,q[i],q[j],dry,clearance,t[j]-t[i]-seconds)
        if not link:
            continue
        checks.append(link)
        start=t[j]-link[0]
        slack=start-t[i]-seconds
        if slack<=.01:
            continue
        revised=events[:n-1]+[dict(events[n-1],end=t[i]),
            dict(events[n],start=t[i],end=start),dict(events[n+1],start=start)]+events[n+2:]
        shorter=dict(events=revised,time_s=t[:i+1]+[start]+t[j:],q7=q[:i+1]+[q[i]]+q[j:])
        _check_clock(shorter)
        leg=insert_trip(shorter,extra,h,waits=[n])
        wait=next(k for k,e in enumerate(leg['events']) if e['phase']=='wait'
                  and abs(e['start']-t[i]-seconds)<1.e-8)
        record=dict(anchor_s=t[h],added_s=seconds,wait_used_s=seconds,advance_s=0.,
                    chord_s=link[0],window_s=[t[a],t[j]],extra_samples=sum(v[2] for v in checks),
                    connection_bound_m=min(v[1] for v in checks))
        yield leg,dict(record,delay_s=0.)
        # The closest insertion pose can itself occupy the shared space.
        # Search earlier stationary poses along the same dry approach.
        for pos in dict.fromkeys((h,(a+h)//2,a)):
            if pos==0:
                continue
            for delay in (slack-.01,.5*slack):
                moved=hold_at_node(_extend_pause(leg,wait,-delay),pos,delay)
                yield moved,dict(record,delay_s=delay,hold_at_s=t[pos])


def _window_review(paths,donor,receiver,task,skip,recovery,pose,distance,dry,clearance,forecast):
    """If the first route displaces a joint window, seek a later dry visit."""
    original=overlap(paths)[0]
    bead, = (e for e in paths[donor]['events'] if e['phase']=='glue' and e['task']==task)
    trip=_retain_dwell(recovery['trip'],bead['end']-bead['start'])
    before=max(p['time_s'][-1] for p in paths.values())
    hits=[]
    options=[]
    for leg,row in _window_legs(paths[receiver],trip,dry,clearance):
        test={**paths,donor:skip['path'],receiver:leg}
        full,pairs=overlap(test)
        if full+1.e-8<original:
            continue
        options.append((test,row,full,pairs))
    while options:
        def rank(item):
            test,row,full,pairs=item
            risk=0.
            if hits and forecast:
                pair,when=hits[-1]
                value=forecast(test,pair,when)
                risk=1. if value is None else float(value)
            return risk,-full,-pairs,row['delay_s']
        best=min(range(len(options)),key=lambda i:rank(options[i]))
        test,row,_,_=options.pop(best)
        a,b=row['window_s']
        times=[t for pair,t in hits]+list(np.arange(a,b,.025))+list(np.arange(0,before,.15))
        probe=_sample_peers(test,pose,distance,.007,times)
        proof=check_peers(test,pose,distance,step=.005) if probe['passed'] else probe
        if proof['passed']:
            return test,proof,dict(row,task=task,source=donor,robot=receiver,tool=trip['events'][1]['tool'],
                original_anchor_s=paths[receiver]['time_s'][recovery['anchor']],
                removed_s=skip['saved_s'],saved_s=before-proof['makespan_s'],
                source_clearance_m=skip['min_bound_m'],receiver_samples=recovery['samples'],
                collisions_rejected=len(hits))
        if receiver not in proof['pair']:
            return None
        hits.append((proof['pair'],proof['time_s']))
    return None


def share_work(fleet,curves,arms,clearance,duration,dry,pose,distance,*,centre_y,speeds,limit,progress,forecast=None):
    """Evaluate new owners at the final clock, refreshing anchors after every move."""
    if limit<=0 or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    paths=fleet['paths']
    history=[]
    attempted=set()
    while len(attempted)<limit:
        for donor,r,k,seeds in _opportunities(paths,curves,arms,centre_y,speeds):
            if (r,k) in attempted or any(h['task']==k for h in history):
                continue
            if len(attempted)>=limit:
                break
            attempted.add((r,k))
            progress(dict(stage='fleet_receiver_transfer',task_id=k,source_robot=donor,robot_id=r,
                          message=f'按 {r} 自身轨位重新求解 {k} 并检查共同时间表'))
            idx=next(i for i,e in enumerate(paths[donor]['events']) if e['phase']=='glue' and e['task']==k)
            skip=bypass_stroke(paths[donor],idx,lambda t,x,y:dry(donor,t,x,y),
                               lambda t,q:clearance(donor,t,q))
            if not skip:
                continue
            for seed in seeds[:3]:
                t=seed['tool']
                recovery=recover_trip(k,curves[k],paths[r],arms[r,t],seed,
                    lambda q:clearance(r,t,q),lambda x,y,on:duration(r,t,x,y,on),
                    anchors=5,staged_anchors=1,clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
                if recovery['stage']!='static_pass':
                    continue
                answer=_review(paths,donor,r,k,skip,recovery,pose,distance)
                if answer is None:
                    answer=_window_review(paths,donor,r,k,skip,recovery,pose,distance,
                        lambda t,x,y:dry(r,t,x,y),lambda t,q:clearance(r,t,q),forecast)
                if answer:
                    paths,proof,row=answer
                    history.append(row)
                    progress(dict(stage='fleet_transfer_accepted',task_id=k,source_robot=donor,robot_id=r,
                                  saved_s=row['saved_s'],wait_used_s=row['wait_used_s'],
                                  message=f'{r} 接手 {k}，全部机械臂对通过净距复核'))
                    break
            else:
                continue
            break
        else:
            break
    if not history:
        return fleet
    summary=execution_summary(paths)
    if sorted(x['seam_id'] for x in summary['scheduled_assignments'])!=sorted(curves):
        raise ValueError('Changed task set after transfer')
    return dict(fleet,paths=paths,report=proof,receiver_transfers=[*fleet.get('receiver_transfers',[]),*history],**summary)


def _move_wait(paths, failure, receiver, pose, distance, forecast):
    """Keep both processing clocks, change where the idle peer waits."""
    from .fleet_repair import _extend_pause
    from .window_schedule import hold_at_node
    pair=failure['pair']
    when=float(failure['time_s'])
    if receiver not in pair:
        return
    peer=next(r for r in pair if r!=receiver)
    path=paths[peer]
    t=path['time_s']
    events=path['events']
    for n,e in enumerate(events):
        if (e['phase']!='wait' or e.get('task') is not None or
                not e['start']<=when<=e['end']):
            continue
        a,b=t.index(e['start']),t.index(e['end'])
        seconds=t[b]-t[a]-.005
        if seconds<=0. or b!=a+1:
            return
        dry=('enter','air','exit')
        shortened=_extend_pause(path,n,-seconds)
        before,after=a,b
        for leg in reversed(events[:n]):
            if leg['phase'] not in dry:break
            before=t.index(leg['start'])
        for leg in events[n+1:]:
            if leg['phase'] not in dry:break
            after=t.index(leg['end'])
        alternatives=[]
        for end,root in ((after,b),(before,a)):
            for i in dict.fromkeys((end,(end+root)//2,(end+3*root)//4,(3*end+root)//4)):
                if i in (a,b,0,len(t)-1):
                    continue
                leg=hold_at_node(shortened,i,seconds)
                trial={**paths,peer:leg}
                probe=_sample_peers(trial,pose,distance,.007,[when])
                if not probe['passed']:
                    continue
                risk=forecast(trial,pair,when) if forecast else None
                score=1. if risk is None else float(risk)
                alternatives.append((score,i,trial))
        for risk,i,trial in sorted(alternatives,key=lambda x:x[:2]):
            local=np.arange(t[before],t[after],.025)
            if _sample_peers(trial,pose,distance,.007,local,dense=True)['passed']:
                yield trial,dict(robot=peer,conflict_s=when,from_s=t[a],
                                 to_s=shortened['time_s'][i],hold_s=seconds,risk=risk)
        return


def _tail_options(paths, curves, arms, centre_y, speeds, limit):
    """Rank on actual carriage positions in world coordinates, not bead names."""
    ends = {r:p['time_s'][-1] for r,p in paths.items()}
    donor = max(ends,key=ends.get)
    p = paths[donor]
    candidates = []
    for r,path in paths.items():
        if ends[r]>=ends[donor]:
            continue
        slack=max((e['end']-e['start'] for e in path['events']
                   if e['phase']=='wait' and e.get('task') is None),default=0.)
        if not slack:
            continue
        receiver=next(arm for (rid,_),arm in arms.items() if rid==r)
        base=receiver.base_zero[:3,3]
        axis=receiver.point_and_jacobian(np.asarray(path['q7'][0]))[2][:,0]
        lo,hi=receiver.axis_bounds[0]
        norm2=axis@axis
        for event in p['events']:
            if event['phase']!='glue' or event['start']<ends[r]:
                continue
            seconds=event['end']-event['start']
            arm=arms[donor,event['tool']]
            origin=arm.base_zero[:3,3]
            if seconds>=slack or (base[1]-centre_y)*(origin[1]-centre_y)<=0:
                continue
            first,last=(p['time_s'].index(event[x]) for x in ('start','end'))
            q=np.asarray(p['q7'][first:last+1])
            direction=arm.point_and_jacobian(q[0])[2][:,0]
            delta=origin-base+q[:,0,None]*direction
            if norm2:
                delta-=np.clip(delta@axis/norm2,lo,hi)[:,None]*axis
            gap=float(np.max(np.linalg.norm(delta,axis=1)))
            candidates.append((gap,ends[r],-seconds,r,event))
    pools={}
    for _,_,_,r,e in sorted(candidates,key=lambda item:item[:3]):
        k=e['task']
        if r not in pools:
            jobs={v['task']:curves[v['task']] for _,_,_,rid,v in candidates if rid==r}
            pools[r]=local_entry_pools({r:paths[r]},jobs,arms,speeds,6)
        if pools[r][k]:
            yield donor,r,e,pools[r][k]
            limit-=1
            if limit<=0:
                break


def _idle_insert(paths, donor, receiver, skip, bead, recovery, speeds, dry, clear, pose, distance, forecast):
    """Spend only stationary slack and preserve the next reservation."""
    p=paths[receiver]
    original=overlap(paths)[0]
    trip=_retain_dwell(recovery['trip'],bead['end']-bead['start'])
    for j,i,slack in _idle_slots(p,trip,speeds):
        expanded,checks=_wrap_trip(trip,p['q7'][i],slack,dry,clear)
        if not expanded:
            continue
        leg=insert_trip(p,expanded,i,waits=[j])
        test={**paths,donor:skip['path'],receiver:leg}
        if overlap(test)[0]+1.e-8<original:
            continue
        grid=np.arange(0.,paths[donor]['time_s'][-1],.1)
        probe=_sample_peers(test,pose,distance,.007,grid,dense=True)
        move=None
        if not probe['passed']:
            for other,record in _move_wait(test,probe,receiver,pose,distance,forecast):
                if _sample_peers(other,pose,distance,.007,grid,dense=True)['passed']:
                    test,move=other,record
                    break
            else:
                continue
        dt=expanded['time_s'][-1]
        return test,dict(source=donor,robot=receiver,task=bead['task'],tool=trip['events'][1]['tool'],
                         peer_wait=move,anchor_s=p['time_s'][i],added_s=dt,wait_used_s=dt,advance_s=0.,
                         receiver_samples=recovery['samples']+sum(c[2] for c in checks),
                         removed_s=skip['saved_s'],source_clearance_m=skip['min_bound_m'],
                         saved_s=max(v['time_s'][-1] for v in paths.values())-
                                 max(v['time_s'][-1] for v in test.values()))


def fill_idle(fleet,curves,arms,clearance,duration,dry,pose,distance,*,centre_y,speeds,limit,progress,forecast=None):
    """Reconstruct late jobs on idle peers; commit only jointly reviewed prefixes."""
    if limit<=0 or fleet['pending'] or not fleet['report']['passed']:
        return fleet
    source=fleet['paths']
    recovered=[]
    for a,r,e,seeds in _tail_options(source,curves,arms,centre_y,speeds,limit):
        k=e['task']
        progress(dict(stage='fleet_receiver_transfer',task_id=k,source_robot=a,robot_id=r,
                      message=f'检查 {r} 的等待时间能否容纳末段任务 {k}'))
        for s in seeds[:2]:
            t=s['tool']
            trip=recover_trip(k,curves[k],source[r],arms[r,t],s,
                lambda q:clearance(r,t,q),lambda x,y,g:duration(r,t,x,y,g),
                anchors=5,staged_anchors=1,clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
            if trip['stage']=='static_pass':
                recovered.append((a,r,e,trip))
                break
    variants=[]
    paths=source
    # Prefer long strokes near the receiver's waiting position.
    def priority(item):
        a,r,e,trip=item
        slots=_idle_slots(source[r],trip['trip'],speeds)
        first=next(slots,None)
        if first is None:
            return float('inf')
        _,i,_=first
        dq=np.subtract(source[r]['q7'][i],trip['trip']['q7'][0])
        return 2*max(np.abs(dq)/speeds)-(e['end']-e['start'])
    for a,r,e,trip in sorted(recovered,key=priority):
        k=e['task']
        idx=next((i for i,x in enumerate(paths[a]['events'])
                  if x['phase']=='glue' and x['task']==k),None)
        if idx is None:
            continue
        skip=bypass_stroke(paths[a],idx,lambda t,x,y:dry(a,t,x,y),lambda t,q:clearance(a,t,q))
        if not skip:
            continue
        result=_idle_insert(paths,a,r,skip,e,trip,speeds,lambda t,x,y:dry(r,t,x,y),
                            lambda t,q:clearance(r,t,q),pose,distance,forecast)
        if result:
            paths,row=result
            variants.append(result)
    while variants:
        test=variants[-1][0]
        proof=check_peers(test,pose,distance,step=.005)
        if proof['passed']:
            summary=execution_summary(test)
            if sorted(x['seam_id'] for x in summary['scheduled_assignments'])!=sorted(curves):
                raise ValueError('Changed task set after transfer')
            moved=[row for _,row in variants]
            for row in moved:
                progress(dict(stage='fleet_transfer_accepted',task_id=row['task'],
                    source_robot=row['source'],robot_id=row['robot'],saved_s=row['saved_s'],
                    wait_used_s=row['wait_used_s'],message='接手机器人已通过整批复核'))
            return dict(fleet,paths=test,report=proof,
                        receiver_transfers=[*fleet.get('receiver_transfers',[]),*moved],**summary)
        variants.pop()
    return fleet


def _handoff_seeds(path,curve,arms,seeds,clearance):
    """Alternate outlets before retrying one outlet from nearby states."""
    from .route_recovery import probe_entry
    rows={}
    for seed in seeds:
        r,t=seed['robot'],seed['tool']
        probe=probe_entry(path,arms[r,t],curve,seed,lambda q:clearance(r,t,q))
        # Direct access to both endpoints is not required. A successful
        # interior approach can still be extended in both directions.
        if probe['stage'] in ('candidate','endpoint'):
            rows.setdefault(t,[]).append((probe['stage']!='candidate',seed['score'],seed))
    for group in rows.values():
        group.sort(key=lambda row:row[:2])
    for j in range(max(map(len,rows.values()),default=0)):
        for _,_,seed in sorted((g[j] for g in rows.values() if j<len(g)),key=lambda row:row[:2]):
            yield seed


def _relaunch_transfer(fleet,donor,receiver,bead,skip,recovery,pose,distance,
                       screen_pose,screen_distance,screen_bounds,limit,forecast,progress):
    """Free all robots' launch times after moving one complete stroke."""
    from .loop_exchange import moving_paths,launch_choices,reserve_choices
    paths=fleet['paths']
    trip=_retain_dwell(recovery['trip'],bead['end']-bead['start'])
    received=insert_trip(paths[receiver],trip,recovery['anchor'])
    variant=moving_paths({**paths,donor:skip['path'],receiver:received})
    before=max(p['time_s'][-1] for p in paths.values())
    lower=max(p['time_s'][-1] for p in variant.values())
    if lower>=before-1.e-7:
        return fleet
    horizon=(before+lower)/2
    step=max(.5,horizon/640)
    sharing=overlap(paths)[0]
    search=launch_choices(variant,{},step,horizon,sharing,
                                   4*limit,screen_pose,screen_distance,screen_bounds)
    revised=reserve_choices(fleet,search,pose,distance,before,sharing,step,limit,forecast,progress)
    if revised is fleet:
        return fleet
    metrics=revised['execution_metrics']
    if metrics['makespan_s']>=before or metrics['simultaneous_all_s']+1.e-8<sharing:
        return fleet
    clock=revised.pop('visit_order')
    clock.pop('blocks')
    if 'visit_order' in fleet:
        revised['visit_order']=fleet['visit_order']
    row=dict(task=bead['task'],source=donor,robot=receiver,tool=trip['events'][1]['tool'],
             removed_s=skip['saved_s'],added_s=trip['time_s'][-1],saved_s=clock['saved_s'],
             source_clearance_m=skip['min_bound_m'],receiver_samples=recovery['samples'],
             anchor_s=paths[receiver]['time_s'][recovery['anchor']],reservations=clock)
    revised['receiver_transfers']=[*fleet.get('receiver_transfers',[]),row]
    return revised


def share_critical_work(fleet,curves,arms,clearance,duration,dry,pose,distance,*,
                        centre_y,speeds,limit,screen_pose,screen_distance,screen_bounds,
                        forecast=None,progress=None):
    """Move a bottleneck task before fixing the overlap windows of all peers."""
    if limit<=0 or fleet['pending'] or not fleet['report']['passed'] or len(fleet['paths'])<2:
        return fleet
    paths=fleet['paths']
    budget=min(limit,len(paths))
    options=_opportunities(paths,curves,arms,centre_y,speeds,flexible=True)
    for donor,r,k,seeds in options:
        path=paths[donor]
        idx=next(i for i,e in enumerate(path['events'])if e['phase']=='glue' and e['task']==k)
        bead=path['events'][idx]
        # Reject an ownership change that cannot shorten the bottleneck.
        skip=bypass_stroke(path,idx,lambda t,x,y:dry(donor,t,x,y),lambda t,q:clearance(donor,t,q))
        budget-=1
        if skip:
            if progress:
                progress(dict(stage='fleet_receiver_transfer',task_id=k,source_robot=donor,robot_id=r,
                              message='重新求解接手路径，联合调整各臂起步时刻'))
            for s in _handoff_seeds(paths[r],curves[k],arms,seeds,clearance):
                t=s['tool']
                recovery=recover_trip(k,curves[k],paths[r],arms[r,t],s,lambda q:clearance(r,t,q),
                         lambda x,y,on:duration(r,t,x,y,on),anchors=5,staged_anchors=1,
                         clearance_cap=getattr(clearance,'upper_bound_m',np.inf))
                if recovery['stage']=='static_pass':
                    revised=_relaunch_transfer(fleet,donor,r,bead,skip,recovery,pose,distance,
                                               screen_pose,screen_distance,screen_bounds,
                                               min(limit,32),forecast,progress)
                    if revised is not fleet:
                        assigned=revised['scheduled_assignments']
                        if sorted(z['seam_id']for z in assigned)!=sorted(curves):
                            raise ValueError('Changed task set after coordinated handoff')
                        if progress:
                            progress(dict(stage='fleet_transfer_accepted',task_id=k,source_robot=donor,
                                          robot_id=r,saved_s=revised['receiver_transfers'][-1]['saved_s'],
                                          message='接手路径和整批共同时间表已通过复核'))
                        return revised
                if budget<=0:
                    break
                budget-=1
        if budget<=0:
            break
    return fleet
