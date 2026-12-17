"""Find rail reversals on gun-off paths with unchanged endpoints and tools."""
from bisect import bisect_left
from itertools import pairwise
from math import ceil, isfinite, fsum
from time import perf_counter


def turn_candidates(path, *, protected=(), steps=32, maximum=60):
    """Generate travel-reducing chords at multiple turning depths.

    The first and last node and every stationary reservation split the
    search. No chord crosses a tool change. Axes use source units, E1 in m.
    """
    times=path['time_s'];qs=path['q7'];n=len(qs)
    if n<3:return []
    tools=path.get('tool_symbols') or [path['tool_symbol']]*n
    if len(times)!=n or len(tools)!=n or len(path['glue_on'])!=n or any(path['glue_on']):
        raise ValueError('A complete gun-off curve is required')
    if not all(isfinite(x) for x in times) or any(a>=b for a,b in pairwise(times)):
        raise ValueError('Increasing travel times required')
    if steps<2 or maximum<1:raise ValueError('Invalid search resolution')
    boundaries={0,n-1,*protected}
    if min(boundaries)<0 or max(boundaries)>=n:raise ValueError('Unknown reserved node')
    for i in range(1,n):
        if tools[i-1]!=tools[i]:boundaries.update((i-1,i))
    x=[q[0] for q in qs];travel=[0.]
    for a,b in pairwise(x):travel.append(travel[-1]+abs(b-a))
    groups={}
    for L,H in pairwise(sorted(boundaries)):
        if H-L<2:continue
        if travel[H]-travel[L]-abs(x[H]-x[L])<1.e-7:continue
        # Sample by travelled distance and elapsed time. Near-duplicate
        # instruction timestamps do not receive extra weight.
        points={L,H}
        for source in (times,travel):
            for k in range(1,steps):
                value=source[L]+(source[H]-source[L])*k/steps
                pos=bisect_left(source,value,L,H+1)
                points.add(min(pos,H))
        direction=0
        for k in range(L+1,H+1):
            delta=x[k]-x[k-1]
            if abs(delta)<=1.e-8:continue
            if direction*delta<0:points.add(k-1)
            direction=delta
        order=sorted(points)
        for b,j in enumerate(order):
            for i in order[:b]:
                if j-i<2:continue
                saved=travel[j]-travel[i]-abs(x[j]-x[i])
                if saved<1.e-7:continue
                elapsed=times[j]-times[i]
                # Group similar endpoints so one obstructed straight chord
                # cannot fill the entire geometric search budget.
                band=(L,int(10*(times[i]-times[L])/(times[H]-times[L])),
                      int(10*(times[j]-times[L])/(times[H]-times[L])))
                value=(saved,elapsed,-abs(x[j]-x[i]),i,j)
                if band not in groups or value>groups[band]:groups[band]=value
    return [dict(first=i,last=j,rail_saved_m=saved,previous_duration_s=duration,tool=tools[i])
            for saved,duration,_,i,j in sorted(groups.values(),reverse=True)[:maximum]]


def qualify_chord(arm,robot,path,proposal,*,limits,air_speed,deadline_s):
    """Shorten time subject to a full-interval serial TCP speed certificate."""
    import numpy as np
    from retained_air_timing import qualify_retained_air_segment
    i,j=proposal['first'],proposal['last']
    qa,qb=(np.asarray(path['q7'][k],float) for k in (i,j))
    delta=qb-qa
    minimum=float(np.max(np.abs(delta)/np.asarray(limits)))
    source=proposal['previous_duration_s']
    if minimum>=source or minimum==0:return None
    # Chord velocities on equal progress intervals give a lower bound on
    # the necessary time. The complete interval certificate decides.
    points=[np.asarray(arm.process_point(qa+delta*k/16)[0]) for k in range(17)]
    minimum=max(minimum,16*max(np.linalg.norm(u-v) for u,v in pairwise(points))/air_speed)
    for factor in (1.04,1.12,1.3,1.6):
        dt=min(source,minimum*factor)
        if perf_counter()>=deadline_s:break
        cert=qualify_retained_air_segment(arm,qa,qb,dt,robot_id=robot,tool_symbol=proposal['tool'],
             rail_speed_m_s=limits[0],joint_speed_limits_rad_s=limits[1:],air_tcp_speed_limit_m_s=air_speed,
             budget_available=lambda:perf_counter()<deadline_s)
        if cert['certified']:
            n=max(1,ceil(dt/.025),ceil(abs(delta[0])/.004),*(ceil(abs(x)/.01) for x in delta[1:]))
            return dict(proposal,duration_s=float(dt),time_saved_s=float(source-dt),
                        intervals=n,certificate=cert,accepted=False,joint_verified=False)
        if dt>=source:break
    return None


def apply_chord(path,proposal):
    """Preserve all untouched instructions and copy selected tool events."""
    from shared_route_common_time import motion_path_id
    i,j=proposal['first'],proposal['last']
    n=len(path['q7'])
    keep=list(range(i+1))+list(range(j,n))
    tools=path.get('tool_symbols') or [path['tool_symbol']]*n
    if not (0<=i<j<n) or any(path['glue_on']) or len(set(tools[i:j+1]))!=1:
        raise ValueError('Only a single-tool gun-off interval may be replaced')
    q=[path['q7'][k]for k in keep]
    t=path['time_s'];dt=proposal['duration_s']
    if not 0<dt<=t[j]-t[i]+1e-10:raise ValueError('Invalid chord duration')
    times=t[:i+1]+[t[i]+dt+(t[k]-t[j]) for k in range(j,n)]
    if any(a>=b for a,b in pairwise(times)):raise ValueError('Lost timing precision')
    symbols=[tools[k]for k in keep]
    result={k:path[k]for k in ('robot_id','tool_symbol','source_tool_symbol','source_task_id',
             'target_task_id','source_mode_id','target_mode_id')if k in path}
    result.update(q7=q,time_s=times,tool_symbols=symbols,glue_on=[False]*len(q),
                  source_node_indices=keep,accepted=False,joint_verified=False,body_self_verified=False,
                  candidate_kind='rail_turn_chord',nozzle_selection_events=[
                  dict(time_s=times[k],q7=q[k],from_tool=symbols[k-1],to_tool=symbols[k],gun_on=False)
                  for k in range(1,len(q))if symbols[k]!=symbols[k-1]])
    if 'robot_id' in result:result['proposal_id']='rail_turn:'+motion_path_id(result['robot_id'],result)
    return result

def propose_exit_turns(components,execution,*,arm_for,limits,air_speed,verify_edge,
                       deadline_s,conflicts=(),maximum_edges=40):
    """Try rail reversals in latest-finish order; keep failed moves local.

    A recorded peer conflict can veto a particular new exit while the other
    arms' improvements remain available. The common-clock solver decides.
    """
    from copy import deepcopy
    from sdk_air_shortcut import path_metrics,remap_air_wait_nodes
    completion={e['robot_id']:e['time_s'] for e in execution['common_clock']['original_events']
                if e['event_code']=='EXECUTION_END'}
    waits=deepcopy(execution.get('air_node_waits_s',{}))
    changes=[];trials=[]
    updated=dict(components,final_exits=[dict(row)for row in components['final_exits']])
    for row in sorted(updated['final_exits'],key=lambda row:-completion[row['robot_id']]):
        r=row['robot_id'];p=row['path'];owner='exit:'+r
        held=waits.get(r,{}).get(owner,{})
        if perf_counter()>=deadline_s:break
        if not p or not p.get('proposal_id'):continue
        for v in turn_candidates(p,protected=list(map(int,held)),maximum=maximum_edges):
            if perf_counter()>=deadline_s:break
            choice=qualify_chord(arm_for(r,v['tool']),r,p,v,limits=limits,
                                 air_speed=air_speed,deadline_s=deadline_s)
            if not choice:continue
            q=apply_chord(dict(p,robot_id=r),choice)
            if (r,q['proposal_id'])in conflicts:break
            i,j=v['first'],v['last']
            evidence=verify_edge(r,p['q7'][i],p['q7'][j],choice['duration_s'],v['tool'])
            trials.append(dict(robot_id=r,first=i,last=j,status=evidence['status']))
            if evidence['status']=='budget_pending':break
            if not evidence['valid'] or evidence['status']!='passed':continue
            if held:waits[r][owner]=remap_air_wait_nodes(held,q['source_node_indices'])
            q.update(original_air_path_id=p['proposal_id'],current_connection_verified=False,
                     source_slices=[],static_geometry_path_reused=False,static_component=None)
            changes.append(dict(robot_id=r,task_id=row['task_id'],role='final_exit',
                operation_id=owner,path=q,original_path_id=p['proposal_id'],chord=choice,
                before=path_metrics(p['q7'],p['time_s']),after=path_metrics(q['q7'],q['time_s'])))
            row['path']=q
            break
    updated.update(start_delay_hints_s=[deepcopy(execution['start_delays_s'])],
                   start_air_node_wait_hints_s=[waits],start_delay_hint_sources=[dict(exact_release_times=True)])
    return dict(components=updated,air_node_waits_s=waits,changes=changes,searches=[],
                exit_trials=trials,changed=bool(changes),accepted=False,joint_verified=False)


