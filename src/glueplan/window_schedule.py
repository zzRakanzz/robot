"""Reserve prefix and suffix chains around an uninterrupted shared glue window."""
from .fleet_launch import delayed, reserve_chains
from .fleet_repair import check_peers
from .insertions import _check_clock
from .fleet_repair import _grid
from bisect import bisect_right
from math import isfinite
import numpy as np


def find_hold(path, robot, peer_path, peer, pose, distance, *, before_s, margin=.007):
    """Maximize clearance while a peer passes. Ties prefer the latest node.

    This proposal covers the stationary portion only. The approach, exit
    and other arms must still be checked on the final clock.
    """
    _check_clock(path)
    _check_clock(peer_path)
    if robot==peer or not isfinite(before_s) or not isfinite(margin) or margin<=0:
        raise ValueError('Invalid hold request')
    t=peer_path['time_s']
    q=np.asarray(peer_path['q7'],float)
    nodes=[]
    for i,time in enumerate(path['time_s'][1:-1],1):
        if time>=before_s:
            break
        if not any(e['phase']=='glue' and e['start']<time<e['end'] for e in path['events']):
            nodes.append((i,pose(robot,np.asarray(path['q7'][i],float)),float('inf')))
    for u in _grid({peer:peer_path},.05):
        if not nodes:
            return None
        k=bisect_right(t,u)-1
        x=q[k] if t[k]==u else q[k]+(q[k+1]-q[k])*((u-t[k])/(t[k+1]-t[k]))
        other=pose(peer,x)
        keep=[]
        for i,obj,minimum in nodes:
            d=distance(obj,other)
            if not isfinite(d):
                raise ValueError('Missing peer evidence')
            if d>=margin:
                keep.append((i,obj,min(minimum,d)))
        nodes=keep
    if nodes:
        i,_,d=max(nodes,key=lambda x:(x[2],x[0]))
        return dict(index=i,minimum_m=d,time_s=path['time_s'][i])


def _slice(p, start, stop, reverse=False):
    # Reverse time only during the search. Commands are emitted in source order.
    t=p['time_s']
    i,j=t.index(start),t.index(stop)
    times=t[i:j+1]
    q=p['q7'][i:j+1]
    events=[e for e in p['events'] if start<=e['start'] and e['end']<=stop]
    if reverse:
        return dict(time_s=[stop-u for u in reversed(times)],q7=q[::-1],
            events=[dict(e,start=stop-e['end'],end=stop-e['start']) for e in reversed(events)])
    return dict(time_s=[u-start for u in times],q7=q,
                events=[dict(e,start=e['start']-start,end=e['end']-start) for e in events])


def _join(parts):
    times=[0.]
    poses=[parts[0]['q7'][0]]
    events=[]
    for p in parts:
        if tuple(poses[-1])!=tuple(p['q7'][0]):
            raise ValueError('Window connection is discontinuous')
        origin=times[-1]
        times.extend(origin+t for t in p['time_s'][1:])
        poses.extend(p['q7'][1:])
        events.extend(dict(e,start=origin+e['start'],end=origin+e['end']) for e in p['events'])
    out=dict(q7=poses,time_s=times,events=events)
    _check_clock(out)
    return out


def hold_at_node(path,index,seconds):
    """Split a gun-off move at a known position, retaining every command."""
    _check_clock(path)
    if not 0<index<len(path['time_s'])-1 or not 0<seconds<float('inf'):
        raise ValueError('Invalid intermediate hold')
    t=path['time_s'][index]
    events=[]
    for e in path['events']:
        if e['start']<t<e['end']:
            if e['phase']=='glue':
                raise ValueError('Cannot interrupt dispensing')
            events.extend([dict(e,end=t),dict(e,start=t)])
        else:
            events.append(e)
    p=dict(path,events=events)
    return _join([_slice(p,0.,t),delayed(_slice(p,t,p['time_s'][-1]),seconds)])


def _split_window(paths,tasks):
    """Schedule one selected glue interval per arm, holding only off-gun.

    Every supplied chain must already include both external connections.
    Delays before the reversed prefix become holds at the glue start.
    """
    if not paths or set(paths)!=set(tasks):
        raise ValueError('Select one task per arm')
    phases={}
    for r,p in paths.items():
        _check_clock(p)
        group=[e for e in p['events'] if e['phase']=='glue' and e['task']==tasks[r]]
        if len(group)!=1 or group[0]['start']==0 or group[0]['end']==p['time_s'][-1]:
            raise ValueError('Expected exactly one connected glue interval')
        phases[r]=group[0]
    span=max(e['end']-e['start'] for e in phases.values())
    before={};window={};after={}
    for r,e in phases.items():
        p=paths[r]
        a,b=e['start'],e['end']
        delay=(span-(b-a))/2
        before[r]=_slice(p,0.,a,True)
        after[r]=_slice(p,b,p['time_s'][-1])
        window[r]=delayed(_slice(p,a,b),delay)
        if delay:
            # Keep an explicit hold on the short arm through the window end.
            block=window[r]
            block['time_s'].append(span)
            block['q7'].append(block['q7'][-1])
            block['events'].append(dict(phase='wait',task=None,tool=e['tool'],
                                       start=block['time_s'][-2],end=span))
    return before,window,after,phases


def reserve_window(paths, tasks, pose, distance, *, step_s=2., max_trials=2000,
                   margin=.007, on_conflict=None,forecast=None,finish_limit_s=None):
    """Schedule around an assigned group, checking the assembled forward clock."""
    before,window,after,phases=_split_window(paths,tasks)
    report=check_peers(window,pose,distance,margin=margin)
    if not report['passed']:
        return dict(passed=False,stage='window',report=report)
    offsets={}
    # Prefix, uninterrupted block and suffix cannot overlap. Reserve at
    # least the longest dry/processing chain on the far side of the block.
    remaining=None if finish_limit_s is None else (
        finish_limit_s+1.e-8-max(p['time_s'][-1] for p in window.values()))
    for name,part in [('entry',before),('exit',after)]:
        limit=remaining
        if name=='entry' and limit is not None:
            limit-=max(p['time_s'][-1] for p in after.values())
        def record(row):
            if on_conflict:
                on_conflict(dict(row,stage=name))
        # Entry is searched backwards. Only feed forward-time histories
        # into the temporal model.
        reservation=reserve_chains(dict(paths=part,source_selections=[],pending_connections=[]),
            pose,distance,step_s=step_s,margin=margin,max_trials=max_trials,on_conflict=record,
            forecast=forecast if name=='exit' else None,finish_limit_s=limit)
        if not reservation['peer_pass']:
            return dict(passed=False,stage=name,report=reservation,offsets=offsets)
        offsets[name]=reservation['starts']
        if remaining is not None:
            remaining-=reservation['report']['makespan_s']
    lead={r:before[r]['time_s'][-1]+offsets['entry'][r] for r in paths}
    horizon=max(lead.values())
    fleet={}
    for r,p in paths.items():
        # Reuse original forward times in the emitted prefix.
        prefix=delayed(_slice(p,0.,phases[r]['start']),horizon-lead[r])
        middle=delayed(window[r],offsets['entry'][r])
        suffix=delayed(after[r],offsets['exit'][r])
        fleet[r]=_join([prefix,middle,suffix])
    report=check_peers(fleet,pose,distance,margin=margin)
    return dict(passed=report['passed'],stage='joint',report=report,offsets=offsets,
                paths=fleet if report['passed'] else {},window_start_s=horizon,
                overlap_s=min(e['end']-e['start'] for e in phases.values()))


def schedule_windows(fleet,windows,pose,distance,*,step_s=.5,max_trials=500,reviewed_chains=None,
                     forecast=None):
    """Test entry and exit of accepted local windows on the entire clock."""
    from itertools import combinations
    from .launch_alignment import overlap
    if not fleet['report']['passed']:raise ValueError('Expected reviewed input')
    paths=dict(fleet['paths'] if reviewed_chains is None else reviewed_chains)
    end=fleet['report']['makespan_s']
    score=overlap(fleet['paths'])
    if reviewed_chains is not None:
        def jobs(group):
            return {r:[(e['task'],e['tool']) for e in p['events'] if e['phase']=='glue']
                    for r,p in group.items()}
        if jobs(paths)!=jobs(fleet['paths']):
            raise ValueError('Rail proposal changed the assigned beads or tools')
    for r,p in paths.items():
        e=p['events'][0]
        if e['phase']=='wait' and e['end']<p['time_s'][-1] and all(
                tuple(q)==tuple(p['q7'][0]) for q in p['q7'][:p['time_s'].index(e['end'])+1]):
            paths[r]=_slice(p,e['end'],p['time_s'][-1])
    rejected={}
    trials=[]
    for row in windows['accepted']:
        tasks=row['tasks']
        before,block,after,_=_split_window(paths,tasks)
        minimum=sum(max(p['time_s'][-1] for p in phase.values())
                    for phase in (before,block,after))
        if minimum>end+1.e-8:
            trials.append(dict(stage='duration',minimum_s=minimum,tasks=tasks))
            continue
        def pair_conflict():
            for stage,part in [('entry',before),('exit',after)]:
                for a,b in combinations(paths,2):
                    key=(stage,a,tasks[a],b,tasks[b])
                    if key in rejected:return dict(rejected[key],reused=True)
                    # At least one arm starts at local zero. If each moving arm
                    # hits its stationary peer in the first tick, no positive
                    # integer delay can work. Check simultaneous starts too.
                    x,y=part[a],part[b]
                    def hits(p,r,q,s):
                        fixed=pose(s,np.asarray(q['q7'][0]))
                        for t,v in zip(p['time_s'][1:],p['q7'][1:]):
                            if t>step_s:break
                            if distance(pose(r,np.asarray(v)),fixed)<.007:return t
                    ta=hits(x,a,y,b)
                    if ta is None:continue
                    tb=hits(y,b,x,a)
                    if tb is None:continue
                    result=check_peers({a:x,b:y},pose,distance)
                    if not result['passed']:
                        rejected[key]=dict(stage=stage,pair=[a,b],reused=False,
                            first_a_s=ta,first_b_s=tb,together_s=result['time_s'])
                        return rejected[key]
        reason=pair_conflict()
        if reason:
            trials.append(dict(reason,tasks=tasks))
            continue
        conflicts=[]
        result=reserve_window(paths,tasks,pose,distance,step_s=step_s,max_trials=max_trials,
                              on_conflict=conflicts.append,forecast=forecast,finish_limit_s=end)
        trials.append(dict(stage=result['stage'],tasks=tasks,passed=result['passed'],
                           first_conflict=conflicts[0] if conflicts else None))
        if not result['passed']:continue
        span=result['report']['makespan_s']
        proposed=overlap(result['paths'])
        if span<=end+1.e-8 and proposed[0]>score[0]:
            windows['schedule_trials']=trials
            return dict(fleet,paths=result['paths'],report=result['report'],
                        window_schedule=dict(tasks=tasks,full_overlap_s=proposed[0],
                            previous_s=score[0],finish_s=span,offsets=result['offsets']))
    windows['schedule_trials']=trials
    return fleet


def select_windows(paths,pose,distance,*,limit=16,margin=.007,predict=None):
    """Propose simultaneous work on connected chains without prescribing task IDs.

    Review the shortlisted windows. Risk can only change the order of
    feasible candidates with equal common dispensing time.
    """
    from itertools import combinations
    from collections import Counter
    from .fleet_windows import aligned_targets
    graph=aligned_targets(paths,pose,distance,limit=limit,margin=margin,
                          prioritize_overlap=True)
    graph['accepted']=[]
    graph['rejected']=[]
    feasible=[]
    for item in graph.pop('targets'):
        _,block,_,_= _split_window(paths,item['tasks'])
        verdict=check_peers(block,pose,distance,margin=margin)
        row=dict(item,peak_risk=None,predicted_pairs=0,report=verdict)
        if verdict['passed']:
            feasible.append((row,block))
        else:
            graph['rejected'].append(row)
    def duration(row):
        return round(row['overlap_s'],6)
    ties=Counter(duration(row) for row,_ in feasible)
    for row,block in feasible:
        risk=[]
        if predict is not None and ties[duration(row)]>1:
            for pair in combinations(block,2):
                value=predict(block,pair)
                if value is not None:
                    if not 0<=value<=1:
                        raise ValueError('Invalid reservation risk')
                    risk.append(float(value))
        row.update(peak_risk=max(risk,default=None),predicted_pairs=len(risk))
        graph['accepted'].append(row)
    graph['accepted'].sort(key=lambda row:(-duration(row),
        row['peak_risk'] if row['peak_risk'] is not None else 1.,row['span_s']))
    return graph
