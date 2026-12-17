"""Align dispensing intervals within the remaining time of each complete chain."""
from .fleet_launch import delayed
from .fleet_repair import check_peers


def overlap(paths):
    changes=[]
    for p in paths.values():
        for e in p['events']:
            if e['phase']=='glue':
                changes.extend([(e['start'],1),(e['end'],-1)])
    count=0
    last=full=pairs=0.
    for time,delta in sorted(changes):
        if count==len(paths) and count>1:full+=time-last
        pairs+=(time-last)*count*(count-1)/2
        count+=delta
        last=time
    return round(full,9),round(pairs,9)


def realign_promoted(fleet,pose,distance,forecast,*,limit=16):
    """Recompute free launch intervals after moving terminal jobs to the front."""
    if not fleet.get('return_promotions') or not limit:
        return fleet
    steps=[]
    for method,args,options in (
        (align_launches,(forecast,),dict(limit=limit)),
        (advance_groups,(forecast,),dict(limit=min(12,limit))),
        (release_tail,(),{}),
    ):
        trial=method(fleet,pose,distance,*args,**options)
        if trial is fleet or not trial['report']['passed']:
            continue
        clock=trial['report']['makespan_s']
        full,pairs=overlap(trial['paths'])
        old_clock=fleet['report']['makespan_s']
        old_full,old_pairs=overlap(fleet['paths'])
        if clock>old_clock+1e-8 or full+1e-8<old_full:
            continue
        if clock>=old_clock-1e-8 and full<=old_full+1e-8 and pairs<=old_pairs+1e-8:
            continue
        steps.append(dict(method=method.__name__,makespan_s=clock,simultaneous_all_s=full,
                          pair_seconds=pairs))
        fleet=trial
    return dict(fleet,promotion_alignment=steps)


def rotate_park_prefix(fleet,pose,distance,*,limit=8):
    """Move a closed prefix behind the same arm's remaining jobs.

    Only leading park waits of other arms are shortened. The suffix and
    peers keep their relative clocks. All changed overlaps are reviewed.
    """
    from .window_schedule import _slice,_join
    from .fleet_repair import _sample_peers
    import numpy as np
    paths=fleet['paths']
    if limit<=0 or len(paths)<2 or not fleet['report']['passed']:return fleet
    end=max(p['time_s'][-1] for p in paths.values())
    waits={}
    for r,p in paths.items():
        e=p['events'][0]
        if (e['phase']=='wait' and e.get('task') is None and e['end']==p['time_s'][1]
                and tuple(p['q7'][0])==tuple(p['q7'][1])):
            waits[r]=e['end']
    leaders=set(paths)-set(waits)
    if len(leaders)!=1:return fleet
    r=next(iter(leaders))
    p=paths[r]
    finish=p['time_s'][-1]
    dry=('air','enter','exit')
    if finish>=end or p['events'][0]['phase'] not in dry or p['events'][-1]['phase'] not in dry:
        return fleet
    park=tuple(p['q7'][0])
    if tuple(p['q7'][-1])!=park:return fleet
    cuts={t for t,q in zip(p['time_s'],p['q7']) if tuple(q)==park}
    options=[]
    es=p['events']
    for i in range(1,len(es)):
        cut=es[i]['start']
        if cut not in cuts or es[i-1]['phase'] not in dry or es[i]['phase'] not in dry:continue
        if not all(any(e['phase']=='glue' for e in group) for group in (es[:i],es[i:])):continue
        delta=min(cut,min(waits.values()))
        score=max(end-delta,finish+cut-delta)
        if score<end:options.append((score,cut,delta))
    before=overlap(paths)[0]
    for _,cut,delta in sorted(options)[:limit]:
        prefix=_slice(p,0.,cut)
        suffix=_slice(p,cut,finish)
        # A transfer through park originally named the next bead. The
        # outbound part now terminates at park after the prefix's last bead.
        prev=next(e['task'] for e in reversed(prefix['events']) if e['phase']=='glue')
        for i in reversed(range(len(prefix['events']))):
            e=prefix['events'][i]
            if e['phase'] not in dry:break
            prefix['events'][i]=dict(e,phase='exit',task=prev)
        trial={r:_join([delayed(suffix,cut-delta),prefix])}
        from .fleet_repair import _extend_pause
        for h,w in waits.items():
            q=paths[h]
            trial[h]=_slice(q,w,q['time_s'][-1]) if w==delta else _extend_pause(q,0,-delta)
        if overlap(trial)[0]<before:continue
        if not _sample_peers(trial,pose,distance,.007,np.arange(0.,end,.25))['passed']:continue
        proof=check_peers(trial,pose,distance,step=.025)
        if proof['passed']:
            return dict(fleet,paths=trial,report=proof,park_rotation=dict(
                robot=r,cut_s=cut,advance_s=delta,saved_s=end-proof['makespan_s']))
    return fleet


def promote_return_group(fleet,pose,distance,*,limit=12,progress=None):
    """Put a closed terminal job group into an idle launch interval.

    Delay the common prefix clock only by the group's excess over the wait.
    Re-evaluate the bottleneck after each accepted rotation.
    """
    from .window_schedule import _slice,_join
    from .fleet_repair import _sample_peers
    import numpy as np
    if not fleet['report']['passed'] or fleet.get('pending') or len(fleet['paths'])<2:return fleet
    paths=fleet['paths']
    dry=('air','enter','exit')
    accepted=[]
    trials=0
    while trials<limit:
        r=max(paths,key=lambda k:paths[k]['time_s'][-1])
        p=_launch_wait(paths[r])
        e=p['events']
        if e[0]['phase']!='wait' or e[0].get('task') is not None:break
        wait=e[0]['end']
        t=p['time_s']
        home=tuple(p['q7'][0])
        if any(tuple(q)!=home for q in p['q7'][:t.index(wait)+1]) or tuple(p['q7'][-1])!=home:break
        others={k:q for k,q in paths.items() if k!=r}
        other_end=max(q['time_s'][-1] for q in others.values())
        before=overlap(paths)[0]
        choices=[]
        for i,event in enumerate(e):
            cut=event['start']
            if cut<=wait or event['phase'] not in dry or e[i-1]['phase'] not in dry:continue
            if tuple(p['q7'][t.index(cut)])!=home:continue
            if not all(any(x['phase']=='glue' for x in part) for part in (e[:i],e[i:])):continue
            extra=max(0.,t[-1]-cut-wait)
            finish=max(cut,other_end)+extra
            if finish<t[-1]-1e-6:choices.append((finish,cut,extra))
        moves=[]
        for finish,cut,extra in sorted(choices):
            slack=max(0.,wait+extra-(t[-1]-cut))
            if slack<1e-8:slack=0.
            for start in dict.fromkeys((0.,slack,slack*.5,slack*.25,slack*.75)):
                moves.append((finish,cut,extra,start,slack-start))
        for finish,cut,extra,start,rest in moves:
            if trials>=limit:break
            trials+=1
            first=_slice(p,cut,t[-1])
            second=_slice(p,wait,cut)
            last=next(x['task'] for x in reversed(second['events']) if x['phase']=='glue')
            for x in reversed(second['events']):
                if x['phase'] not in dry:break
                x.update(phase='exit',task=last)
            candidate={k:delayed(q,extra) for k,q in others.items()}
            candidate[r]=_join([delayed(first,start),delayed(second,rest)])
            if overlap(candidate)[0]+1e-8<before:continue
            if not _sample_peers(candidate,pose,distance,.007,np.arange(0.,finish,.2))['passed']:continue
            proof=check_peers(candidate,pose,distance,step=.025)
            if not proof['passed'] or proof['makespan_s']>=t[-1]-1e-6:continue
            change=dict(robot=r,cut_s=cut,start_s=start,common_delay_s=extra,
                        advanced_tasks=[x['task'] for x in first['events'] if x['phase']=='glue'],
                        saved_s=t[-1]-proof['makespan_s'])
            if progress:progress(dict(stage='fleet_promote_return',robot_id=r,**change))
            accepted.append(change)
            paths=candidate
            fleet=dict(fleet,paths=paths,report=proof,return_promotions=accepted)
            break
        else:break
    return fleet


def advance_last_wait(fleet,pose,distance,*,limit=32,step_s=1.):
    """Advance the last finisher, shifting peers only at observed conflicts."""
    from math import isfinite,ceil
    from itertools import combinations
    from .fleet_repair import _extend_pause,_sample_peers
    import numpy as np
    if not isfinite(step_s) or step_s<=0:raise ValueError('Expected a positive clock step')
    paths=fleet['paths']
    if limit<1 or len(paths)<2 or not fleet['report']['passed']:return fleet
    finish={r:p['time_s'][-1] for r,p in paths.items()}
    last=max(finish,key=finish.get)
    lead=finish[last]-max(t for r,t in finish.items() if r!=last)
    if lead<=1e-8:return fleet
    available={}
    for r,p in paths.items():
        for j,e in reversed(list(enumerate(p['events']))):
            if e['phase']=='wait' and e.get('task') is None and e['end']<finish[r]:
                available[r]=(j,e['end']-e['start'])
                break
    if last not in available:return fleet
    before=overlap(paths)
    cap=min(lead,available[last][1]-1e-7)
    if cap<1e-7:return fleet
    # Cap advances at the second finish. Further advances alone cannot
    # improve the makespan. Use a fractional step for narrow windows.
    delta=max(step_s,cap/limit)
    moves=sorted({cap,*[i*delta for i in range(1,ceil(cap/delta))]},reverse=True)
    queue=[{last:x} for x in moves]
    seen=set()
    failures={}
    tested=0
    while queue and tested<limit:
        shifts=queue.pop(0)
        key=tuple(sorted(shifts.items()))
        if key in seen:continue
        seen.add(key)
        test=dict(paths)
        for r,x in shifts.items():test[r]=_extend_pause(paths[r],available[r][0],-x)
        if overlap(test)[0]<before[0]:continue
        tested+=1
        for a,b in combinations(paths,2):
            if a not in shifts and b not in shifts:continue
            pair_key=(a,b,shifts.get(a),shifts.get(b))
            if pair_key in failures:
                proof=failures[pair_key]
                break
            start=min(test[r]['events'][available[r][0]]['end'] for r in (a,b) if r in shifts)
            stop=max(test[r]['time_s'][-1] for r in (a,b))
            proof=_sample_peers({a:test[a],b:test[b]},pose,distance,.007,np.arange(start,stop,.25))
            if not proof['passed']:
                failures[pair_key]=proof
                break
        else:
            proof=check_peers(test,pose,distance,step=.025)
            if proof['passed']:
                return dict(fleet,paths=test,report=proof,last_wait_repair=dict(
                    tested=tested,advances_s=shifts,saved_s=finish[last]-proof['makespan_s']))
        for peer in proof['pair']:
            if peer in shifts or peer not in available:continue
            j,span=available[peer]
            for advance in (shifts[last],min(step_s,shifts[last])):
                if advance<span-1e-8 and paths[peer]['events'][j]['end']-advance<=proof['time_s']:
                    queue.insert(0,{**shifts,peer:advance})
    return fleet


def exchange_park_wait(fleet,pose,distance,*,limit=64,shift=.5):
    """Advance the last finisher and let the blocking peer yield at park."""
    from .window_schedule import _slice,_join,hold_at_node
    from .fleet_repair import _sample_peers
    import numpy as np
    paths=fleet['paths']
    if len(paths)<2 or limit<1:return fleet
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    end=p['time_s'][-1]
    if any(x['time_s'][-1]>=end for k,x in paths.items() if k!=r):return fleet
    park=tuple(p['q7'][0])
    for e in reversed(p['events']):
        a,b=e['start'],e['end']
        if e['phase']!='wait' or not 0<a<b<end:continue
        i,j=p['time_s'].index(a),p['time_s'].index(b)
        if all(tuple(q)==park for q in p['q7'][i:j+1]):break
    else:return fleet
    advanced=dict(paths)
    advanced[r]=_join([_slice(p,0.,a),_slice(p,b,end)])
    before=overlap(paths)[0]
    def assess(candidate,peer=None,delay=0.):
        if overlap(candidate)[0]<before:return None
        report=check_peers(candidate,pose,distance,step=.025)
        if report['passed']:
            return dict(fleet,paths=candidate,report=report,park_exchange=dict(
                advanced=r,removed_wait_s=b-a,yielding=peer,delay_s=delay,
                saved_s=end-report['makespan_s']))
        return report
    conflict=_sample_peers(advanced,pose,distance,.007,np.arange(a,end,.25))
    if conflict['passed']:
        conflict=assess(advanced)
        if not conflict:return fleet
        if 'paths' in conflict:return conflict
    if r not in conflict['pair']:return fleet
    s=next(k for k in conflict['pair'] if k!=r)
    other=paths[s]
    anchors=[i for i,(t,q) in enumerate(zip(other['time_s'],other['q7']))
             if 0<t<conflict['time_s'] and tuple(q)==tuple(other['q7'][0])
             and any(ev['start']==t and ev['phase'] in ('air','enter') for ev in other['events'])]
    if not anchors:return fleet
    index=anchors[-1]
    first=min(a,other['time_s'][index])
    samples=np.arange(first,end,.25)
    evidence=[conflict['time_s']]
    for n in range(1,limit+1):
        d=n*shift
        if other['time_s'][-1]+d>=end:break
        proposal=dict(advanced)
        proposal[s]=hold_at_node(other,index,d)
        pair={r:advanced[r],s:proposal[s]}
        if not _sample_peers(pair,pose,distance,.007,evidence[-6:])['passed']:continue
        trial=_sample_peers(pair,pose,distance,.007,samples)
        if not trial['passed']:
            evidence.append(trial['time_s'])
            continue
        result=assess(proposal,s,d)
        if result and 'paths' in result:return result
    return fleet


def align_park_departure(fleet,pose,distance,*,limit=24):
    """Delay a closed tail at park without increasing fleet completion time."""
    from .window_schedule import hold_at_node
    from .fleet_repair import _sample_peers
    paths=fleet['paths']
    if len(paths)<2 or limit<1:return fleet
    end=max(p['time_s'][-1] for p in paths.values())
    original=overlap(paths)[0]
    moves=[]
    for robot,path in paths.items():
        slack=end-path['time_s'][-1]
        if slack<=0 or tuple(path['q7'][0])!=tuple(path['q7'][-1]):continue
        windows=[(0.,end)]
        for peer,other in paths.items():
            if peer==robot:continue
            windows=[(max(a,e['start']),min(b,e['end'])) for a,b in windows
                     for e in other['events'] if e['phase']=='glue'
                     and e['start']<b and e['end']>a]
            if not windows:break
        if not windows:continue
        for event in path['events']:
            if event['phase'] not in ('air','enter') or not event['start']:continue
            i=path['time_s'].index(event['start'])
            if tuple(path['q7'][i])!=tuple(path['q7'][0]):continue
            active=[(e['start'],e['end']) for e in path['events'] if e['phase']=='glue'
                    and e['start']>=event['start']]
            # The common duration is piecewise linear in the departure delay.
            changes={0.:0,slack:0}
            for s,t in active:
                for a,b in windows:
                    for d,sign in ((a-t,1),(a-s,-1),(b-t,-1),(b-s,1)):
                        if d<=slack:changes[d]=changes.get(d,0)+sign
            slope=0
            gain=last=0.
            for d in sorted(changes):
                if d>0:
                    gain+=slope*(d-last)
                    last=d
                    if gain>1.e-8:moves.append((-round(gain,9),d,robot,i))
                slope+=changes[d]
    rejected={}
    for _,delay,r,i in sorted(moves)[:limit]:
        proposal=dict(paths)
        proposal[r]=hold_at_node(paths[r],i,delay)
        if proposal[r]['time_s'][-1]>end+1.e-9:continue
        after=overlap(proposal)[0]
        if after<=original:continue
        if len(paths[r]['q7'])>100:
            start=paths[r]['time_s'][i]
            stop=max(proposal[r]['time_s'][-1],paths[r]['time_s'][-1])
            witnesses=rejected.setdefault((r,i),[])
            probes=witnesses[-8:]+[start+j*.25 for j in range(int((stop-start)*4)+1)]
            fail=None
            for peer in paths:
                if peer==r:continue
                pair=_sample_peers({r:proposal[r],peer:paths[peer]},pose,distance,.007,probes)
                if not pair['passed']:
                    fail=pair['time_s']
                    break
            if fail is not None:
                witnesses.append(fail)
                continue
        report=check_peers(proposal,pose,distance,step=.025)
        if report['passed']:
            return dict(fleet,paths=proposal,report=report,
                        park_departure=dict(robot=r,index=i,delay_s=delay,before_s=original,after_s=after))
    return fleet


def wait_window_candidates(paths):
    """Slide a whole chain section between two stationary waits."""
    from .wait_moves import _overlap
    from .insertions import _check_clock
    end=max(p['time_s'][-1] for p in paths.values())
    if len(paths)<2:return
    for r,p in paths.items():
        events=p['events']
        windows=_overlap(v['events'] for k,v in paths.items() if k!=r)
        if not windows:continue
        times=p['time_s'];q=p['q7']
        waits=[]
        for i,e in enumerate(events):
            if e['phase']!='wait':continue
            a=times.index(e['start'])
            if times[a+1]==e['end'] and tuple(q[a])==tuple(q[a+1]):
                waits.append(i)
        for i,left in enumerate(waits):
            right=waits[i+1] if i+1<len(waits) else len(events)
            lo=events[left]['start']-events[left]['end']+.03
            hi=(events[right]['end']-events[right]['start']-.03 if right<len(events)
                else end-times[-1])
            shifts={}
            for e in events[left+1:right]:
                if e['phase']!='glue':continue
                for a,b in windows:
                    for delta in (a-e['start'],b-e['end'],(a+b-e['start']-e['end'])/2):
                        if lo<=delta<=hi and abs(delta)>1e-7:
                            shifts[delta]=(max(a,e['start']+delta)+min(b,e['end']+delta))/2
            for delta,t in shifts.items():
                def move(s):
                    if s<events[left]['end'] or (right<len(events) and s>events[right]['start']):return s
                    return s+delta
                shifted=dict(p,time_s=[move(s) for s in times],
                    events=[dict(e,start=move(e['start']),end=move(e['end'])) for e in events])
                _check_clock(shifted)
                yield r,left,right,delta,t,shifted


def move_hold(path,index,stop):
    """Move a wait forward over air motion, preserving the original arrival time."""
    from .insertions import _check_clock
    events=path['events']
    pause=events[index]
    if pause['phase']!='wait' or stop<=index+1 or stop>=len(events):return None
    if any(e['phase']!='air' for e in events[index+1:stop]):return None
    a=path['time_s'].index(pause['start'])
    b=path['time_s'].index(events[stop]['start'])
    q=path['q7']
    if path['time_s'][a+1]!=pause['end'] or tuple(q[a])!=tuple(q[a+1]):return None
    dt=pause['end']-pause['start']
    times=path['time_s']
    shifted=times[:a+1]+[t-dt for t in times[a+2:b+1]]+times[b:]
    def early(t):return pause['start'] if t==pause['end'] else t-dt
    air=[dict(e,start=early(e['start']),end=early(e['end'])) for e in events[index+1:stop]]
    held=dict(pause,start=early(times[b]),end=times[b],tool=air[-1]['tool'])
    new=dict(path,time_s=shifted,q7=q[:a+1]+q[a+2:b+1]+q[b:],
             events=events[:index]+air+[held]+events[stop:])
    _check_clock(new)
    return new


def align_wait_windows(fleet,pose,distance,forecast,limit=24):
    from .fleet_repair import _sample_peers
    if not fleet['report']['passed']:return fleet
    paths=fleet['paths']
    before=overlap(paths)
    options={}
    for r,i,j,d,t,p in wait_window_candidates(paths):
        score=overlap({**paths,r:p})
        if score[0]<=before[0]:continue
        key=(r,i,j,d)
        rank=(-score[0],-score[1],abs(d))
        if key not in options or rank<options[key][0]:
            options[key]=(rank,d,t,p)
    ranked=[]
    for (r,i,j,_),(rank,d,t,p) in sorted(options.items(),key=lambda item:item[1][0])[:limit]:
        test={**paths,r:p}
        risks=[forecast(test,(r,k),t) for k in paths if k!=r]
        risk=max((x for x in risks if x is not None),default=1.)
        ranked.append((rank[0],risk,rank[1],r,i,j,d,t,p))
    trials=[]
    moved=set()
    for _,risk,_,r,i,j,d,t,p in sorted(ranked):
        test={**paths,r:p}
        start=p['events'][i]['start']
        stop=p['events'][j]['end'] if j<len(p['events']) else max(paths[r]['time_s'][-1],p['time_s'][-1])
        # Fast rejection only. Recheck all command times and all pairs before acceptance.
        sample=_sample_peers(test,pose,distance,.007,(start+k*.25 for k in range(int((stop-start)/.25)+1)))
        proof=check_peers(test,pose,distance) if sample['passed'] else sample
        trials.append(dict(robot=r,left=i,right=j,shift_s=d,forecast_time_s=t,risk=risk,
                           passed=proof['passed'],conflict_s=proof.get('time_s')))
        if (not proof['passed'] and d>0 and (r,i,j) not in moved and r in proof['pair']
                and start<=proof['time_s']<p['events'][i]['end']):
            moved.add((r,i,j))
            first=next((z for z in range(i+1,j) if p['events'][z]['phase']!='air'),j)
            for stop_at in range(first,i+1,-1):
                variant=move_hold(p,i,stop_at)
                if not variant:continue
                test={**paths,r:variant}
                sample=_sample_peers(test,pose,distance,.007,[proof['time_s']])
                if not sample['passed']:continue
                sample=_sample_peers(test,pose,distance,.007,(start+k*.25 for k in range(int((stop-start)/.25)+1)))
                if not sample['passed']:continue
                proof=check_peers(test,pose,distance)
                trials.append(dict(robot=r,wait_before=stop_at,shift_s=d,passed=proof['passed']))
                if proof['passed']:break
        if proof['passed']:
            return dict(fleet,paths=test,report=proof,wait_alignment=dict(trials=trials,
                previous_full_overlap_s=before[0],full_overlap_s=overlap(test)[0]))
    return dict(fleet,wait_alignment=dict(trials=trials,previous_full_overlap_s=before[0],full_overlap_s=before[0]))


def extend_overlap(fleet,pose,distance,forecast,*,limit=110,progress=None):
    """Align a local dispensing interval with the limiting arm, retaining prior work."""
    from .window_schedule import hold_at_node
    from .fleet_repair import _sample_peers
    from itertools import product,combinations,islice
    import numpy as np
    paths=fleet['paths']
    if not fleet['report']['passed'] or len(paths)<2:return fleet
    critical=max(paths,key=lambda r:paths[r]['time_s'][-1])
    end=paths[critical]['time_s'][-1]
    beads={r:[e for e in p['events'] if e['phase']=='glue'] for r,p in paths.items()}
    if not all(beads.values()):return fleet
    before=overlap(paths)[0]
    def mid(e):return (e['start']+e['end'])/2
    candidates=[]
    for event in beads[critical]:
        t=mid(event)
        choices={}
        for r,events in beads.items():
            if r==critical:continue
            slack=end-paths[r]['time_s'][-1]
            choices[r]=[(a,max(0.,t-mid(a))) for a in events
                        if 0<=t-mid(a)<=slack or a['start']<=t<mid(a)][-3:]
        if not all(choices.values()):continue
        for group in islice(product(*choices.values()),limit):
            bundle={critical:(event,0.),**dict(zip(choices,group))}
            left=max(a['start']+s for a,s in bundle.values())
            right=min(a['end']+s for a,s in bundle.values())
            if right-left<=1e-5:continue
            cost=sum(s for a,s in group)
            if cost<=1e-8:continue
            candidates.append(((right-left)/(1+cost*len(beads[critical])/end),t,bundle))
    # A long critical bead can contain several short peer windows away
    # from its midpoint. Keep those peers fixed and shift a single suffix.
    from .wait_moves import _overlap
    singles=[]
    for r,events in beads.items():
        slack=end-paths[r]['time_s'][-1]
        if slack<=1e-8:continue
        windows=_overlap(p['events'] for k,p in paths.items() if k!=r)
        for left,right in windows:
            t=(left+right)/2
            for event in events:
                delta=t-mid(event)
                if not 1e-8<delta<=slack:continue
                span=min(right-left,event['end']-event['start'])
                singles.append((span/(1+delta/end),t,{r:(event,delta)}))
    def shift(bundle,phase):
        trial=dict(paths)
        for r,(event,delta) in bundle.items():
            if delta<=1e-8:continue
            p=paths[r]
            origin=event['start']
            if phase!='start':
                air=[a for a in p['events'] if a['phase'] in ('air','enter','exit') and a['end']<=origin]
                if air:origin=air[-1]['start']
                if phase=='previous':
                    origin=max((a['end'] for a in beads[r] if a['end']<=event['start']),default=origin)
            trial[r]=hold_at_node(p,p['time_s'].index(origin),delta) if origin else delayed(p,delta)
        return trial
    tested=[]
    for _,t,bundle in (sorted(candidates,key=lambda x:-x[0])[:limit]+
                       sorted(singles,key=lambda x:-x[0])[:limit]):
        trial=shift(bundle,'start')
        score=overlap(trial)[0]
        if score<=before+1e-7:continue
        if not _sample_peers(trial,pose,distance,.007,[t])['passed']:continue
        risks=[forecast(trial,pair,t) for pair in combinations(paths,2)]
        risk=max((v for v in risks if v is not None),default=1.)
        tested.append((-score,risk,t,bundle))
    witnesses=[]
    for _,risk,t,bundle in sorted(tested,key=lambda x:x[:2]):
        for phase in ('start','approach','previous'):
            trial=shift(bundle,phase)
            score=overlap(trial)[0]
            if score<=before+1e-7:continue
            report=_sample_peers(trial,pose,distance,.007,[t,*witnesses[-20:]])
            if report['passed']:
                report=_sample_peers(trial,pose,distance,.007,np.arange(0.,end,.25))
            if report['passed']:report=check_peers(trial,pose,distance,step=.025)
            info=dict(anchor_s=t,risk=risk,phase=phase,passed=report['passed'],
                      pair=report.get('pair'),time_s=report.get('time_s'),full_overlap_s=score,
                      previous_overlap_s=before,offsets={r:s for r,(a,s) in bundle.items()})
            if progress:progress(info)
            if report['passed']:
                if report['makespan_s']<=end+1e-8:
                    return dict(fleet,paths=trial,report=report,local_alignment=info)
            else:witnesses.append(report['time_s'])
    return fleet


def release_tail(fleet,pose,distance,steps=28):
    """Shorten an internal wait of the last finisher without losing shared glue time."""
    from .fleet_repair import _extend_pause,_sample_peers
    import numpy as np
    if not fleet['report']['passed']:return fleet
    paths=fleet['paths']
    r=max(paths,key=lambda k:paths[k]['time_s'][-1])
    p=paths[r]
    end=p['time_s'][-1]
    other=max((q['time_s'][-1] for k,q in paths.items() if k!=r),default=0.)
    if end<=other+1e-7:return fleet
    before=overlap(paths)[0]
    witnesses=[]
    for i in range(len(p['events'])-2,0,-1):
        e=p['events'][i]
        if e['phase']!='wait' or e['end']-e['start']<=.06:continue
        a=p['time_s'].index(e['start'])
        if p['time_s'][a+1]!=e['end'] or tuple(p['q7'][a])!=tuple(p['q7'][a+1]):continue
        for cut in np.linspace(e['end']-e['start']-.03,.03,steps):
            trial=dict(paths)
            trial[r]=_extend_pause(p,i,-float(cut))
            score=overlap(trial)[0]
            if score+1e-8<before:continue
            grid=np.arange(e['end']-cut,max(other,end-cut),.25)
            report=_sample_peers(trial,pose,distance,.007,witnesses+list(grid))
            if report['passed']:report=check_peers(trial,pose,distance)
            if report['passed']:
                info=dict(robot=r,index=i,cut_s=float(cut),finish_s=report['makespan_s'],
                          previous_finish_s=end,full_overlap_s=score)
                return dict(fleet,paths=trial,report=report,tail_release=info)
            witnesses.append(report['time_s'])
    return fleet


def advance_groups(fleet,pose,distance,forecast,limit=12,progress=None):
    """Advance a late chain together with peers, keeping their relative reservations."""
    from itertools import combinations
    from .wait_moves import _overlap
    from .fleet_repair import _extend_pause,_sample_peers
    if not fleet['report']['passed']:return fleet
    paths=fleet['paths']
    end=max(p['time_s'][-1] for p in paths.values())
    late=max(paths,key=lambda r:paths[r]['time_s'][-1])
    slack={r:p['time_s'][1]-.03 for r,p in paths.items()
           if p['events'][0]['phase']=='wait' and p['events'][0]['end']==p['time_s'][1]
           and tuple(p['q7'][0])==tuple(p['q7'][1]) and p['time_s'][1]>.03}
    if late not in slack or len(paths)<2:return fleet
    before=overlap(paths)[0]
    groups=[(late,)]+[(late,r) for r in slack if r!=late]
    groups.append(tuple(slack))
    def shifted(group,delta):
        return {r:_extend_pause(p,0,-delta) if r in group else p for r,p in paths.items()}
    choices=[]
    for group in dict.fromkeys(tuple(sorted(g)) for g in groups):
        moving=_overlap(paths[r]['events'] for r in group)
        fixed=_overlap(p['events'] for r,p in paths.items() if r not in group)
        if len(group)==len(paths):continue
        cap=min(slack[r] for r in group)
        seen=set()
        for a,b in moving:
            for c,d in fixed:
                delta=min(cap,(a+b-c-d)*.5)
                if delta<=1e-6 or delta in seen:continue
                lo,hi=max(a-delta,c),min(b-delta,d)
                if hi<=lo:continue
                seen.add(delta)
                finish=max(p['time_s'][-1]-(delta if r in group else 0.) for r,p in paths.items())
                if finish>=end-1e-7:continue
                score=sum(max(0.,min(v-delta,y)-max(u-delta,x)) for u,v in moving for x,y in fixed)
                if score+1e-8>=before:
                    choices.append((finish,-score,group,delta,(lo+hi)*.5))
    # Reserve a first trial for each group before repeating a single-arm shift.
    ranks={}
    ordered=[]
    for choice in sorted(choices):
        group=choice[2]
        rank=ranks.get(group,0)
        ordered.append((rank,choice))
        ranks[group]=rank+1
    ranked=[]
    for _,(finish,neg,group,delta,t) in sorted(ordered)[:limit]:
        trial=shifted(group,delta)
        if not _sample_peers(trial,pose,distance,.007,[t])['passed']:continue
        risks=[forecast(trial,(r,s),t) for r,s in combinations(paths,2) if (r in group)!=(s in group)]
        risk=max((v for v in risks if v is not None),default=1.)
        ranked.append((finish,neg,risk,group,delta,t))
    witnesses=[]
    for finish,neg,risk,group,delta,t in sorted(ranked):
        trial=shifted(group,delta)
        report=_sample_peers(trial,pose,distance,.007,witnesses+[i*.25 for i in range(int(finish*4)+1)])
        if report['passed']:report=check_peers(trial,pose,distance)
        info=dict(group=group,advance_s=delta,previous_finish_s=end,finish_s=finish,
                  full_overlap_s=-neg,anchor_s=t,risk=risk,passed=report['passed'],
                  pair=report.get('pair'),time_s=report.get('time_s'))
        if progress:progress(info)
        if report['passed']:return dict(fleet,paths=trial,report=report,group_advance=info)
        witnesses.append(report['time_s'])
    return fleet


def _shared_windows(paths,events,advance,slack,shifted,pose,distance,forecast,limit):
    """Reserve the longest two motion chains, then fit other arms into their overlap."""
    from .fleet_repair import _sample_peers
    if limit<=0 or len(paths)<3 or not all(events.values()):return
    order=sorted(paths,key=lambda r:slack[r]+advance.get(r,0.))
    a,b,*free=order
    free.sort(key=lambda r:len(events[r]))
    order=[a,b,*free]
    end=max(p['time_s'][-1] for p in paths.values())
    windows=[]
    for x in events[a]:
        for y in events[b]:
            lo=max(x['start'],y['start'])
            hi=min(x['end'],y['end'])
            if hi>lo:windows.append((hi-lo,(hi+lo)/2))
    witnesses={}
    budget=limit*24
    incumbent=overlap(paths)[0]
    def clear(test,r,h,t):
        pair={r:test[r],h:test[h]}
        times=witnesses.setdefault((r,h),[])
        for samples in ([t,*times],(i*.45 for i in range(int(end/.45)+1)),
                        (i*.08 for i in range(int(end/.08)+1))):
            proof=_sample_peers(pair,pose,distance,.007,samples)
            if not proof['passed']:
                times[:]=[proof['time_s'],*times[:12]]
                return False
        return True
    def fit(key,risk):
        nonlocal budget
        if len(key)==len(free):
            yield key,risk,t
            return
        r=free[len(key)]
        options=[]
        for e in events[r]:
            s=t-(e['start']+e['end'])/2
            if -advance.get(r,0.)<=s<=slack[r]:
                options.append((-min(span,e['end']-e['start']),abs(s),s))
        ranked=[]
        for duration,_,s in sorted(options)[:limit*4]:
            trial=key+((r,s),)
            score=forecast(shifted(trial),(r,a),t)
            ranked.append((duration,score if score is not None else 1.,trial))
        for _,score,trial in sorted(ranked):
            if budget<=0:return
            test=shifted(trial)
            # Even an ideal remaining arm cannot exceed the common dispensing
            # time of the chains already placed. Prune before geometry queries.
            if incumbent and overlap({k:test[k] for k in order[:len(trial)+2]})[0]<=incumbent:
                continue
            budget-=1
            if all(clear(test,r,h,t) for h in order[:len(key)+2]):
                yield from fit(trial,max(risk,score))
    for span,t in sorted(windows,reverse=True):
        if budget<=0:return
        yield from fit((),0.)


def _launch_wait(path):
    """Combine identical idle reservations without dropping a tool or task boundary."""
    from .fleet_repair import _continuous_waits
    free=[]
    for j,e in enumerate(path['events']):
        if e['phase']!='wait' or e.get('task') is not None:break
        free.append(j)
    if len(free)<2:return path
    merged,_=_continuous_waits(path,free)
    stop=merged['events'][0]['end']
    index=path['time_s'].index(stop)
    if index<=1:return path
    if any(tuple(q)!=tuple(path['q7'][0]) for q in path['q7'][1:index+1]):return path
    return dict(merged,time_s=[0.,*path['time_s'][index:]],q7=[path['q7'][0],*path['q7'][index:]])


def align_launches(fleet,pose,distance,forecast,limit=6):
    """Keep the geometry, task order and process speeds of each accepted chain."""
    if not fleet['report']['passed']:return fleet
    paths=fleet['paths']
    idle={r for r,p in paths.items() if len(p['events'])==1 and p['events'][0]['phase']=='hold'
          and all(tuple(q)==tuple(p['q7'][0]) for q in p['q7'])}
    active={r:_launch_wait(p) for r,p in paths.items() if r not in idle}
    if not active:return fleet
    end=max(p['time_s'][-1] for p in active.values())
    base=dict(paths)
    base.update(active)
    for r in idle:
        p=paths[r]
        base[r]=dict(p,q7=[p['q7'][0],p['q7'][-1]],time_s=[0.,end],
                     events=[dict(p['events'][0],end=end)])
    events={r:[e for e in p['events'] if e['phase']=='glue'] for r,p in active.items()}
    slack={r:end-p['time_s'][-1] for r,p in active.items()}
    from .fleet_repair import _extend_pause,_sample_peers
    advance={r:p['events'][0]['end']-.03 for r,p in active.items()
             if p['events'][0]['phase']=='wait' and p['events'][0]['end']==p['time_s'][1]
             and tuple(p['q7'][0])==tuple(p['q7'][1]) and p['time_s'][1]>.03}
    def shifted(key):
        return {**base,**{r:_extend_pause(base[r],0,s) if r in advance else delayed(base[r],s)
                         for r,s in key}}
    before=overlap(paths)
    choices={}
    for anchor,chain in events.items():
        for e in chain:
            for f in (0.,.5,1.):
                def point(g):return g['start']+f*(g['end']-g['start'])
                t=point(e)
                shifts={}
                nearest={}
                for r,glue in events.items():
                    if r==anchor:continue
                    options=[t-point(g) for g in glue if -advance.get(r,0.)<=t-point(g)<=slack[r]]
                    later=[s for s in options if s>1e-8]
                    if later:shifts[r]=min(later)
                    if options and abs(s:=min(options,key=abs))>1e-8:nearest[r]=s
                for proposal in (shifts,nearest):
                    key=tuple(sorted(proposal.items()))
                    if not key or key in choices:continue
                    score=overlap(shifted(key))
                    if score>before:choices[key]=(score,t,anchor)
    ranked=[]
    for key in sorted(choices,key=lambda k:(choices[k][0],-sum(abs(s) for r,s in k)),reverse=True)[:limit]:
        score,t,anchor=choices[key]
        test=shifted(key)
        risks=[forecast(test,(anchor,r),t) for r,s in key]
        risk=max((x for x in risks if x is not None),default=None)
        ranked.append((-score[0],-score[1],risk if risk is not None else 1.,sum(abs(s) for r,s in key),key))
    trials=[]
    def proposals():
        yield from sorted(ranked)
        # On a repeated pair conflict preserve that pair's reviewed timing.
        # Only move other arms within their available start slack.
        if len(trials)>=2 and len({tuple(x['pair']) for x in trials})==1:
            locked=set(trials[0]['pair'])
            seen={row[-1] for row in ranked}
            alternatives=[]
            def preserve_pair(key):
                yield tuple((r,s) for r,s in key if r not in locked)
                for r,s in key:
                    if r in locked and all(-advance.get(k,0.)<=s<=slack[k] for k in locked):
                        yield tuple(sorted((k,s) for k in locked))
            for free,t,anchor in ((v,t,a) for key,(_,t,a) in list(choices.items())
                                  for v in preserve_pair(key)):
                if not free or free in seen:continue
                seen.add(free)
                score=overlap(shifted(free))
                if score<=before:continue
                choices[free]=(score,t,anchor)
                alternatives.append((-score[0],-score[1],None,sum(abs(s) for r,s in free),free))
            yield from sorted(alternatives)[:limit]
        if not idle and (before[0]==0 or any(active[r] is not paths[r] for r in active)):
            from itertools import islice
            windows=_shared_windows(paths,events,advance,slack,shifted,pose,distance,forecast,limit)
            for key,risk,t in islice(windows,limit):
                score=overlap(shifted(key))
                if score[0]<=before[0]:continue
                choices[key]=(score,t,None)
                yield (-score[0],-score[1],risk,sum(abs(s) for r,s in key),key)
        yield (0.,0.,None,0.,())
    for _,_,risk,_,key in proposals():
        test=shifted(key) if key or idle else paths
        if key:
            report=_sample_peers(test,pose,distance,.007,[choices[key][1]])
            if report['passed']:
                report=_sample_peers(test,pose,distance,.007,(k*.25 for k in range(int(end*4)+1)))
            if report['passed']:report=check_peers(test,pose,distance,step=.025)
        else:report=check_peers(test,pose,distance) if idle else fleet['report']
        trials.append(dict(delays=dict(key),risk=risk,passed=report['passed'],pair=report.get('pair')))
        if report['passed']:
            end=report['makespan_s']
            return dict(fleet,paths=test,report=report,launch_alignment=dict(
                previous_finish_s=fleet['report']['makespan_s'],finish_s=end,
                full_overlap_s=overlap(test)[0],pair_seconds=overlap(test)[1],
                previous_full_overlap_s=before[0],previous_pair_seconds=before[1],
                idle=sorted(idle),delays=dict(key),trials=trials))
    return fleet
