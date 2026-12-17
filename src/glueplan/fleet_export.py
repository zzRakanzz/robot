"""Export the accepted fleet clock, including inserted and retimed excursions."""
import csv
import io
import json
import re
from hashlib import sha256
from itertools import combinations
from .fleet_repair import _grid
from .insertions import _check_clock


def transitions(r,path,initial_tool,terminal_tool=None):
    _check_clock(path)
    t=path['time_s']
    q=path['q7']
    ix={s:i for i,s in enumerate(t)}
    tool=initial_tool
    events=path['events']
    nodes=[]
    # An inserted excursion can split a previous bead from its own exit.
    # Resolve each completion independently, even when the exits are nested.
    final={}
    for i,e in enumerate(events):
        if e['phase']=='glue' or (e['phase']=='exit' and e['task'] in final):
            final[e['task']]=i
    completions={}
    for name,j in final.items():
        while (j+1<len(events) and events[j+1]['phase'] in ('wait','hold','exit')
               and events[j+1]['task'] in (None,name)):
            j+=1
        completions[j]=name
    def emit(code,k,on=False,phase='hold'):
        nodes.append(dict(robot_id=r,time_s=t[k],q7=q[k],phase=phase,tool_symbol=tool,
                          owner_id=r+'-'+str(i),seam_id=task,event_code=code,glue_on=on))
    for i,e in enumerate(events):
        a,b=ix[e['start']],ix[e['end']]
        task=e['task']
        if not i:emit('EXECUTION_START',a)
        if e['tool'] and tool!=e['tool']:
            tool=e['tool']
            emit('NOZZLE_SELECT',a)
        phase=e['phase']
        active=phase=='glue'
        hold=phase in ('wait','hold')
        if not hold and not e['tool']:
            raise ValueError('Missing motion tool')
        if hold:
            emit('WAIT_START',a)
            phase='hold'
        else:
            emit('MOTION_START',a)
            if active:
                phase='process'
                emit('DISPENSE_ON',a,True)
                emit('DISPENSE_START',a,True,phase)
            else:
                emit('AIR_MOVE_START',a,False,phase)
        for k in range(a+1,b):emit('PATH_SAMPLE',k,active,phase)
        if hold:
            emit('WAIT_END',b)
        else:
            if active:
                emit('DISPENSE_END',b,True,phase)
                emit('DISPENSE_OFF',b)
            else:emit('AIR_MOVE_END',b)
            emit('MOTION_END',b)
        if i in completions:
            task=completions[i]
            emit('TASK_COMPLETE',b)
    if terminal_tool is not None and terminal_tool!=tool:
        tool=terminal_tool
        emit('NOZZLE_SELECT',b)
    emit('EXECUTION_END',b)
    return nodes


def _check_report(fleet):
    paths=fleet['paths']
    report=fleet['report']
    checks=report['checks']
    expected=set(combinations(sorted(paths),2))
    if (not report['passed'] or len(checks)!=len(expected) or
        {tuple(sorted(c['pair'])) for c in checks}!=expected or
        not all(c['count']>0 and c['minimum_m']>=.007 for c in checks) or
        max(p['time_s'][-1] for p in paths.values())!=report['makespan_s']):
        raise ValueError('Missing fleet clearance proof')


def build_clock(fleet,initial_tools,digest):
    from shared_route_common_time import _state
    _check_report(fleet)
    paths=fleet['paths']
    report=fleet['report']
    events={r:transitions(r,p,initial_tools[r],fleet.get('terminal_tools',{}).get(r))
            for r,p in paths.items()}
    nodes=sorted((e for group in events.values() for e in group),key=lambda e:e['time_s'])
    for seq,e in enumerate(nodes,1):e['sequence']=seq
    times={r:[e['time_s'] for e in group] for r,group in events.items()}
    rows=[dict(time_s=t,robots={r:_state(group,t,times[r]) for r,group in events.items()})
          for t in _grid(paths,.05)]
    return dict(robot_ids=list(paths),original_events=nodes,rows=rows,
                clock_sha256=digest,makespan_s=report['makespan_s'],report=report)


def execution_summary(paths):
    """Sweep actual valve intervals. Parked arms remain idle until the fleet finishes."""
    span=max(p['time_s'][-1] for p in paths.values())
    edges={0.:0,span:0}
    arms={}
    rows=[]
    for r,p in paths.items():
        _check_clock(p)
        end=p['time_s'][-1]
        q=p['q7']
        stats=dict(task_count=0,dispense_s=0.,air_s=0.,hold_s=0.,finish_s=end,
                   parked_after_finish_s=span-end,initial_q7=q[0],terminal_q7=q[-1],
                   rail_travel_m=sum(abs(b[0]-a[0]) for a,b in zip(q,q[1:])))
        arms[r]=stats
        for e in p['events']:
            a,b=e['start'],e['end']
            if e['phase']!='glue':
                stats['hold_s' if e['phase'] in ('hold','wait') else 'air_s']+=b-a
                continue
            stats['task_count']+=1
            stats['dispense_s']+=b-a
            rows.append(dict(robot_id=r,order=stats['task_count'],seam_id=e['task'],
                             tool_symbol=e['tool'],start_s=a,end_s=b,dispense_s=b-a))
            edges[a]=edges.get(a,0)+1
            edges[b]=edges.get(b,0)-1
    durations=[0.]*(len(paths)+1)
    count=0
    prev=0.
    for time,delta in sorted(edges.items()):
        durations[count]+=time-prev
        count+=delta
        prev=time
    metrics=dict(makespan_s=span,robots=arms,seconds_by_dispensing_count=durations,
                 simultaneous_all_s=durations[-1],peak_dispensing=max(i for i,d in enumerate(durations) if d>0))
    return dict(scheduled_assignments=rows,execution_metrics=metrics)


def recovery_rows(fleet,assignments,digest):
    """One decision record per requested bead. Only the final clock assigns work."""
    from collections import defaultdict
    launch=fleet['launch_owners']
    history=defaultdict(list)
    turns=defaultdict(list)
    branches=defaultdict(list)
    shifts=defaultdict(int)
    conflicts={}
    accepted={}
    for event in fleet['attempts']:
        key=event['task']
        shifts[key]+=event.get('rejected_shifts',0)
        if event.get('first_conflicts'):
            conflicts.setdefault(key,event['first_conflicts'][0])
        if event.get('human_turn'):
            turns[event['task']].append(event['human_turn'])
        if event.get('branch_stats'):
            branches[key].append(event['branch_stats'])
        if event['stage']=='accepted':
            for task in event.get('group_tasks',[event['task']]):
                accepted[task]=event.get('method') or 'local_insertion'
        elif event['stage']!='superseded':
            history[event['task']].append(event)
    for item in (fleet.get('peer_retry') or {}).get('accepted',[]):
        for task in item['tasks']:accepted[task]='peer_retry'
    transfers=defaultdict(list)
    for row in fleet.get('receiver_transfers',[]):
        transfers[row['task']].append(row)
    final={a['seam_id']:a for a in assignments}
    for task in sorted(final.keys()|set(fleet['pending'])):
        a=final.get(task,{})
        events=history[task]
        failures=[]
        for e in events:
            stage=e['stage']
            if stage=='entry_search':
                if e['joined'] or not e['calls']:continue
            elif stage=='early_rejected':stage=e['reason']
            failures.append(stage)
        rows=turns[task]
        conflict=conflicts.get(task,{})
        status='pending' if not a else 'initial' if task in launch else 'recovered'
        handoffs=transfers[task]
        last=handoffs[-1] if handoffs else {}
        yield dict(seam_id=task,status=status,launch_robot=launch.get(task),
                   robot_id=a.get('robot_id'),order=a.get('order'),tool_symbol=a.get('tool_symbol'),
                   start_s=a.get('start_s'),end_s=a.get('end_s'),
                   recovery_method=accepted.get(task) if status=='recovered' else None,
                   blocked_candidates=failures.count('blocked'),
                   endpoint_failures=failures.count('endpoint'),
                   budget_stops=failures.count('budget'),
                   follow_failures=sum(k in ('follow','refine') for k in failures),
                   connection_failures=sum(k in ('connection','entry_search') for k in failures),
                   peer_conflicts=failures.count('peer_conflict'),
                   rejected_shifts=shifts[task],
                   first_trial_pair='|'.join(conflict.get('pair',[])),
                   first_trial_time_s=conflict.get('time_s'),first_trial_gap_m=conflict.get('gap_m'),
                   last_rejection=failures[-1] if failures else None,
                   turn_diagnoses=len(rows),wrist_priority_requests=sum(int(x['adjust_wrist']) for x in rows),
                   reordered_searches=sum(x['order_changed'] for x in branches[task]),
                   expanded_searches=sum(x['expanded'] for x in branches[task]),
                   expanded_seed_hits=sum(x['expanded'] and x['first_hit'] is not None for x in branches[task]),
                   seed_queries=sum(x['seed_queries'] for x in branches[task]),
                   fleet_sha256=digest,transfer_count=len(handoffs),
                   last_transfer_from=last.get('source'),
                   last_transfer_saved_s=last.get('saved_s'),
                   joint_relaunch=bool(last.get('reservations')),
                   field_ranked_searches=sum(bool(x.get('field_ranked')) for x in branches[task]))


def tables(station,fleet,binding):
    from current_path_export import export_current_paths
    digest=binding['fleet_sha256']
    initial={r:v['source_initial_tool_symbol']for r,v in station.scenario.profile.to_dict()['robots'].items()}
    clock=build_clock(fleet,initial,digest)
    summary=dict(allocation_assignment_id=binding['assignment_id'],research_assignment_id=digest)
    data=dict(clock=clock,binding=binding,batch_id=digest,owners={})
    out=export_current_paths(station,data,summary)
    stream=io.StringIO(newline='')
    execution=execution_summary(fleet['paths'])
    writer=csv.DictWriter(stream,['robot_id','order','seam_id','tool_symbol','start_s','end_s','dispense_s'])
    writer.writeheader()
    writer.writerows(execution['scheduled_assignments'])
    records=list(recovery_rows(fleet,execution['scheduled_assignments'],digest))
    if records:
        audit=io.StringIO(newline='')
        csv_out=csv.DictWriter(audit,fieldnames=list(records[0]))
        csv_out.writeheader()
        csv_out.writerows(records)
        out['files'].append(dict(name='route_recovery.csv',content='\ufeff'+audit.getvalue()))
    out['files'].extend([dict(name='task_allocation.csv',content='\ufeff'+stream.getvalue()),
                         dict(name='fleet.json',content=json.dumps(fleet,ensure_ascii=False,allow_nan=False))])
    return dict(out,**binding,**execution,controller_certified=False,process_qualified=False)


def _source(station):
    # The scenario includes the loaded physical inputs. The profile identifies
    # the task and motion constraints, independent of ZIP encoding or paths.
    return dict(scenario_id=station.scenario.scenario_id,
                planning_profile_id=station.scenario.profile.profile_id)


def read_reviewed(station, directory):
    """Read the native simulation export of a completed request."""
    path=directory/'计算来源.json'
    info=json.loads(path.read_bytes())
    raw=(directory/'fleet.json').read_bytes()
    if (info.get('execution_domain')!='virtual_tcp_route_simulation' or
            any(info.get(k)!=v for k,v in _source(station).items())):
        raise ValueError('Export the reviewed batch from this station and planning profile')
    if sha256(raw).hexdigest()!=info['fleet_sha256']:
        raise ValueError('The exported fleet changed after verification')
    fleet=json.loads(raw)
    if (fleet['binding']!={k:info[k] for k in ('run_id','assignment_id','scope')} or
            info['joint_verified'] is not True or info['pending'] or fleet['pending']):
        raise ValueError('Expected a complete batch matching its review')
    ids=[e['task'] for p in fleet['paths'].values() for e in p['events'] if e['phase']=='glue']
    if (not ids or len(set(ids))!=len(ids) or len(ids)!=info['verified_count'] or
            sorted(ids)!=sorted(info['requested_task_ids']) or not set(ids)<=set(station.seams)
            or set(fleet['paths'])!=set(station.robots)):
        raise ValueError('The execution roster or requested tasks changed')
    _check_report(fleet)
    return fleet,info


def export_fleet(station,request):
    run=request['paper_run_id']
    scope=request['fleet_scope']
    if not re.fullmatch('[a-f0-9]{32}',run) or not re.fullmatch('[a-f0-9]{64}',scope):
        raise ValueError('Invalid fleet reference')
    folder=station.results_dir/'paper_closed_loop'/run
    result=json.loads((folder/'result.json').read_bytes())
    payload=(folder/'fleet_refinement'/scope/'fleet.json').read_bytes()
    digest=sha256(payload).hexdigest()
    fleet=json.loads(payload)
    if (digest!=request['fleet_sha256'] or result['assignment_id']!=request['assignment_id']
        or result['scenario_id']!=station.scenario.scenario_id
        or result['planning_profile_id']!=station.scenario.profile.profile_id
        or result['physical_components']!=station.paper_physical_components
        or fleet['binding']!=dict(run_id=run,assignment_id=request['assignment_id'],scope=scope)):
        raise ValueError('Fleet changed since planning')
    tasks=[e['task'] for p in fleet['paths'].values() for e in p['events'] if e['phase']=='glue']
    if sorted(tasks+fleet['pending'])!=sorted(result['requested_task_ids']):
        raise ValueError('Incomplete fleet accounting')
    return tables(station,fleet,dict(fleet['binding'],**_source(station),
                  requested_task_ids=result['requested_task_ids'],fleet_sha256=digest,pending=fleet['pending'],
                  verified_count=len(tasks),joint_verified=not fleet['pending'],execution_domain=result['execution_domain']))
