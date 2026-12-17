"""Tighten current air durations using actual serial-arm TCP speed bounds."""
from copy import deepcopy
from time import perf_counter
from math import ceil


def qualified_outlet_duration(arms,first,last,*,robot_id,rail_speed_m_s,
                              joint_speed_limits_rad_s,air_tcp_speed_limit_m_s,
                              budget_available):
    """Time a moving gun-off edge under all specified physical outlet limits.

    The midpoint velocity plus a curvature bound controls the whole interval.
    A separate serial-chain check must certify every outlet before returning.
    """
    import numpy as np
    from retained_air_timing import qualify_retained_air_segment
    x=np.asarray(first,float);y=np.asarray(last,float)
    limits=np.r_[rail_speed_m_s,joint_speed_limits_rad_s]
    speed=float(air_tcp_speed_limit_m_s)
    if (not arms or x.shape!=limits.shape or y.shape!=x.shape or x.ndim!=1
            or not np.isfinite(np.r_[x,y,limits,speed]).all() or min(limits)<=0 or speed<=0):
        raise ValueError('Expected registered outlets, finite axes and positive limits')
    delta=y-x
    if not np.any(delta):raise ValueError('A stationary wait must retain its duration')
    dt=max(.001,float(np.max(np.abs(delta)/limits)))
    for symbol in sorted(arms):
        arm=arms[symbol]
        if not budget_available():return None
        tip=arm.physical_tip+arm.virtual_extension_m*arm.spray_axis
        tip=arm.mount[:3,:3]@tip+arm.mount[:3,3]
        lengths=np.r_[np.linalg.norm(np.diff(arm.pivots,axis=0),axis=1),np.linalg.norm(tip-arm.pivots[-1])]
        omega=np.cumsum(np.abs(delta[1:])*np.linalg.norm(arm.axes,axis=1))
        curvature=lengths@(omega**2)
        n=1
        while n<64 and curvature/(2*n)>max(.005,dt*speed*.08):n*=2
        peak=0.
        for i in range(n):
            if not budget_available():return None
            J=arm.point_and_jacobian(x+delta*((i+.5)/n))[2]
            peak=max(peak,float(np.linalg.norm(J@delta)))
        dt=max(dt,(peak+curvature/(2*n))/speed)
    dt=float(dt*1.05)
    receipts={}
    for symbol,arm in arms.items():
        proof=qualify_retained_air_segment(arm,x,y,dt,robot_id=robot_id,tool_symbol=symbol,
            rail_speed_m_s=rail_speed_m_s,joint_speed_limits_rad_s=joint_speed_limits_rad_s,
            air_tcp_speed_limit_m_s=speed,budget_available=budget_available)
        if not proof['certified']:return None
        receipts[symbol]=proof['certificate_id']
    return dict(duration_s=dt,outlet_certificates=receipts)


def compress_shared_time(chains,lower_bounds,*,protect_parallel=None):
    """Retain the exact path in joint fleet space under a piecewise linear clock.

    Moving edges with overlapping interiors share a scale factor, including
    transitive overlaps. Waiting poses impose no slope constraint. Bound keys
    are per-robot edge indices. Keep simultaneous process intervals at full
    duration when at least protect_parallel outlets are active.
    """
    from bisect import bisect_right
    from math import isfinite
    from copy import deepcopy
    if protect_parallel is None:protect_parallel=len(chains)
    if not chains or protect_parallel<1:raise ValueError('Expected active fleet and a positive overlap threshold')
    moving=[];changes={}
    for r,p in chains.items():
        times=p['time_s'];states=p['q7']
        if (len(times)!=len(states) or not times or times[0]!=0.
                or not all(isfinite(t) for t in times)):
            raise ValueError('Expected finite aligned paths starting at zero')
        for j,(a,b) in enumerate(zip(times,times[1:])):
            if b<=a:raise ValueError('Non-increasing clock')
            if tuple(states[j])==tuple(states[j+1]):continue
            dt=lower_bounds[r][j]
            if not isfinite(dt) or dt<=0 or dt>b-a+1.e-9:
                raise ValueError('Missing or infeasible moving edge duration')
            moving.append((a,b,min(1.,dt/(b-a))))
        for e in p['events']:
            if not 0<=e['start']<=e['end']<=times[-1]:raise ValueError('Event outside clock')
            if e['phase']=='glue':
                for t,sign in ((e['start'],1),(e['end'],-1)):
                    changes[t]=changes.get(t,0)+sign
    count=0;prior=0.
    for t in sorted(changes):
        if count>=protect_parallel and prior<t:moving.append((prior,t,1.))
        prior=t;count+=changes[t]
    groups=[]
    for a,b,k in sorted(moving):
        if groups and a<groups[-1][1]:
            x,y,z=groups[-1];groups[-1]=(x,max(y,b),max(z,k))
        else:groups.append((a,b,k))
    starts=[];saved=[];gain=0.
    for a,b,k in groups:
        starts.append(a);saved.append(gain);gain+=(b-a)*(1.-k)
    def convert(t):
        i=bisect_right(starts,t)-1
        if i<0:return t
        a,b,k=groups[i]
        return t-saved[i]-(min(b,t)-a)*(1.-k)
    out=deepcopy(chains)
    for p in out.values():
        p['time_s']=[convert(t)for t in p['time_s']]
        if any(b<=a for a,b in zip(p['time_s'],p['time_s'][1:])):raise ValueError('Clock precision loss')
        for e in p['events']:
            e.update(start=convert(e['start']),end=convert(e['end']))
    return out,dict(groups=len(groups),compressed=sum(k<1.-1.e-9 for _,_,k in groups),saved_s=gain)


def minimize_air_port_changes(path, groups, qualifies):
    """Minimize gun-off changes, then changed labels. Keep original q7 and times."""
    ports=path['tool_symbols']
    source=path.get('source_tool_symbol') or ports[0]
    end=path['tool_symbol']
    choices=sorted(set([source,end,*ports]))
    if not path['glue_on'] or len(path['glue_on'])!=len(ports):return None
    if len(choices)==1 or any(path['glue_on']) or len(ports)<2:return None
    if any(k not in groups for k in choices) or any(groups[k]!=groups[source] for k in choices):return None
    old=int(source!=ports[0])+sum(a!=b for a,b in zip(ports,ports[1:]))
    if old<=int(source!=end) or ports[-1]!=end:return None
    cost={source:(0,0)}
    history=[]
    for i,current in enumerate(ports[:-1]):
        parent={};new={}
        for port in choices:
            if current!=port and not qualifies(i,port):continue
            count,edits,prev=min((c+(port!=p),e+(port!=current),p)for p,(c,e)in cost.items())
            parent[port]=prev
            new[port]=(count,edits)
        history.append(parent)
        cost=new
    total,_,port=min((c+(p!=end),e,p)for p,(c,e)in cost.items())
    if total>=old:return None
    chain=[end]
    for parent in reversed(history):
        chain.append(port)
        port=parent[port]
    labels=chain[::-1]
    events=port_events(path,labels)
    return dict(tool_symbols=labels,nozzle_selection_events=events)

def port_events(path,labels):
    source=path.get('source_tool_symbol') or labels[0]
    return [dict(time_s=path['time_s'][i],q7=path['q7'][i],from_tool=a,to_tool=b,gun_on=False)
            for i,(a,b) in enumerate(zip([source]+labels,labels))if a!=b]


def retimed_ports(candidate,robot,source,limits,deadline_s):
    from retained_air_timing import qualify_retained_air_segment
    import numpy as np
    ports=candidate['tool_symbols']
    symbols=set(ports+[candidate.get('source_tool_symbol') or ports[0]])
    if len(symbols)<2:return
    groups={t:tuple(np.asarray(source.arm(robot,t).mount).ravel()) for t in symbols}
    checked={}
    def qualifies(i,port):
        if perf_counter()>=deadline_s:return False
        ts=candidate['time_s'];dt=ts[i+1]-ts[i]
        if dt<=0:return False
        a,b=candidate['q7'][i:i+2]
        proof=qualify_retained_air_segment(source.arm(robot,port),a,b,dt,robot_id=robot,tool_symbol=port,
            **limits,budget_available=lambda:perf_counter()<deadline_s)
        if proof['certified']:checked[i,port]=proof
        return proof['certified']
    change=minimize_air_port_changes(candidate,groups,qualifies)
    if change:
        for i,(a,b)in enumerate(zip(ports,change['tool_symbols'])):
            if a!=b:
                candidate['air_timing_certificates'][i].update(status='kinematically_qualified',certificate=checked[i,b])
        candidate.update(change)


def propose_qualified_air_retiming(station,components,execution,source,*,settings,deadline_s,maximum_paths=None):
    import numpy as np
    from paper_cooperative_runtime import read
    from retained_air_timing import qualify_retained_air_segment
    from sdk_air_shortcut import path_metrics
    from shared_route_common_time import fingerprint
    config=read(station.root/'station_config.json')
    completion={e['robot_id']:e['time_s']for e in execution['common_clock']['original_events']if e['event_code']=='EXECUTION_END'}
    choices=[dict(robot_id=robot,task_id=op['task_id'],role='incoming_air',operation_id='air:'+robot+':'+op['task_id'],
        path=op['incoming_air_path'])for robot,chain in components['robot_chains'].items()for op in chain]
    choices.extend(dict(robot_id=r['robot_id'],task_id=r['task_id'],role='final_exit',operation_id='exit:'+r['robot_id'],path=r['path'])
        for r in components['final_exits'])
    groups={robot:[]for robot in components['robot_chains']}
    for row in choices:groups[row['robot_id']].append(row)
    for rows in groups.values():rows.sort(key=lambda r:(-r['path']['time_s'][-1],r['operation_id']))
    robots=sorted(groups,key=lambda r:(-completion[r],r))
    # Serve every arm before taking another motion of the current critical
    # arm. This also keeps a finite FK budget useful for whole-station repair.
    choices=[groups[r][i]for i in range(max(map(len,groups.values()),default=0))for r in robots if i<len(groups[r])]
    limit=len(choices)if maximum_paths is None else maximum_paths
    updated=deepcopy(components);changes=[];qualifications=[]
    for row in choices:
        if len(changes)>=limit or perf_counter()>=deadline_s:break
        path=row['path'];robot=row['robot_id'];tools=path.get('tool_symbols')or[path['tool_symbol']]*len(path['q7'])
        if any(path.get('glue_on',[])):raise ValueError('Air timing cannot change a processing path')
        times=[0.];certificates=[]
        for i,(qa,qb,ta,tb)in enumerate(zip(path['q7'],path['q7'][1:],path['time_s'],path['time_s'][1:])):
            original=tb-ta;duration=original;certificate=None
            if original>0 and perf_counter()<deadline_s:
                for fraction in(.5,.75):
                    local_deadline=min(deadline_s,perf_counter()+1.)
                    receipt=qualify_retained_air_segment(source.arm(robot,tools[i]),qa,qb,original*fraction,
                        robot_id=robot,tool_symbol=tools[i],
                        rail_speed_m_s=min(settings['rail_speed_m_s'],config['planning_rail_speed_limit_m_s']),
                        joint_speed_limits_rad_s=np.deg2rad(config['planning_joint_speed_limits_deg_s']),
                        air_tcp_speed_limit_m_s=min(settings['air_speed_m_s'],config['air_tcp_speed_limit_m_s']),
                        budget_available=lambda:perf_counter()<local_deadline)
                    if receipt['certified']:
                        duration=original*fraction;certificate=receipt;break
            times.append(times[-1]+duration)
            certificates.append(dict(segment_index=i,original_duration_s=original,duration_s=duration,
                status='unchanged'if certificate is None else'kinematically_qualified',certificate=certificate))
        saving=path['time_s'][-1]-times[-1]
        qualifications.append(dict(robot_id=robot,operation_id=row['operation_id'],saving_s=saving))
        if saving<=1e-8:continue
        candidate=deepcopy(path);candidate.update(time_s=times,accepted=False,joint_verified=False,
            body_self_verified=False,current_connection_verified=False,static_component=None,
            source_slices=[],source_node_indices=list(range(len(path['q7']))),
            candidate_kind='qualified_same_geometry_air_retiming',air_timing_certificates=certificates)
        candidate.update(tool_symbols=list(tools),nozzle_selection_events=port_events(candidate,list(tools)))
        if path.get('candidate_kind')=='shortest_retained_spatial_path' and perf_counter()<deadline_s:
            retimed_ports(candidate,robot,source,dict(
                rail_speed_m_s=min(settings['rail_speed_m_s'],config['planning_rail_speed_limit_m_s']),
                joint_speed_limits_rad_s=np.deg2rad(config['planning_joint_speed_limits_deg_s']),
                air_tcp_speed_limit_m_s=min(settings['air_speed_m_s'],config['air_tcp_speed_limit_m_s'])),deadline_s)
        candidate['proposal_id']='air_retime:'+fingerprint([path['proposal_id'],times,candidate['tool_symbols']])
        if row['role']=='incoming_air':
            next(o for o in updated['robot_chains'][robot]if o['task_id']==row['task_id'])['incoming_air_path']=candidate
        else:next(o for o in updated['final_exits']if o['robot_id']==robot)['path']=candidate
        changes.append(dict(robot_id=robot,task_id=row['task_id'],role=row['role'],operation_id=row['operation_id'],
            original_path_id=path['proposal_id'],path=candidate,before=path_metrics(path['q7'],path['time_s']),
            after=path_metrics(candidate['q7'],times)))
    waits=deepcopy(execution.get('air_node_waits_s',{}))
    updated['start_delay_hints_s']=[deepcopy(execution['start_delays_s'])];updated['start_air_node_wait_hints_s']=[waits]
    updated.pop('start_delay_hint_sources',None)
    return dict(components=updated,changes=changes,searches=[],changed=bool(changes),air_node_waits_s=waits,
        timing_qualification=qualifications,accepted=False,joint_verified=False,
        full_static_and_common_clock_reverification_required=True)


def propose_retiming_phase_hints(source_execution,target_execution,*,minimum_overlap_s,processing_groups=(),maximum_hints=6,quantum_s=.025):
    """Transport a processing group, then repair its releases on new air times.

    Path/time changes invalidate peer clearance, including for a previously
    compatible group. These controls carry numeric alignment, not acceptance.
    """
    from math import isfinite
    def spans(execution):
        opened={};result={};ends={};events=execution['common_clock']['original_events']
        for e in sorted(events,key=lambda e:(e['time_s'],e['sequence'])):
            r=e['robot_id'];code=e['event_code'];at=e['time_s']
            if code=='DISPENSE_START':opened[r]=e
            elif code=='DISPENSE_END':
                begin=opened.pop(r);key=(r,begin['seam_id'],begin['owner_id'])
                if e['seam_id']!=begin['seam_id']or at<=begin['time_s']or key in result:raise ValueError('Invalid unique processing interval')
                result[key]=dict(start_s=begin['time_s'],end_s=at,duration_s=at-begin['time_s'],tool_symbol=begin['tool_symbol'])
            elif code=='EXECUTION_END':ends[r]=at
        if opened:raise ValueError('Incomplete processing intervals')
        return result,ends
    if not isfinite(minimum_overlap_s)or minimum_overlap_s<0 or not isfinite(quantum_s)or quantum_s<=0:
        raise ValueError('Finite processing overlap and positive release quantum required')
    old,_=spans(source_execution);new,ends=spans(target_execution)
    if set(old)!=set(new)or any(abs(v['duration_s']-new[k]['duration_s'])>1e-8 for k,v in old.items()):
        raise ValueError('Timing repair requires unchanged processing intervals and assignment')
    robots=sorted({k[0]for k in old})
    if len(robots)<2:return []
    def windows(intervals):
        points=sorted([(v['start_s'],1,k)for k,v in intervals.items()]+[(v['end_s'],-1,k)for k,v in intervals.items()])
        active={};last=0.;out=[]
        for at,kind,key in points:
            if len(active)==len(robots)and at>last:out.append((last,at,dict(active)))
            if kind==1:active[key[0]]=key
            else:active.pop(key[0],None)
            last=at
        return out
    groups=[dict(group=group,starts={r:old[key]['start_s']for r,key in group.items()},
        origin='current_common_processing_window')for _,_,group in sorted(windows(old),key=lambda row:-(row[1]-row[0]))]
    for proposal in processing_groups:
        selected=proposal['selected_tasks']
        if set(selected)!=set(robots):continue
        group={r:(r,t['task_id'],t['mode_id'])for r,t in selected.items()}
        if any(key not in old for key in group.values()):continue
        groups.append(dict(group=group,starts=proposal['phase_start_s'],origin='numeric_processing_group'))
    hints=[];seen=set()
    for candidate_group in groups:
        group=candidate_group['group'];starts=candidate_group['starts']
        for alignment in('retained_relative_offsets','aligned_processing_starts'):
            origin=max(starts.values())
            offsets={r:starts[r]-origin if alignment=='retained_relative_offsets'else 0. for r in group}
            at=max(new[key]['start_s']-offsets[r]for r,key in group.items())
            delays={r:0. for r in ends}
            for r,key in group.items():delays[r]=max(0.,ceil((at+offsets[r]-new[key]['start_s']-1e-10)/quantum_s)*quantum_s)
            signature=tuple(sorted((r,round(d,9))for r,d in delays.items()))
            if signature in seen:continue
            shifted={key:dict(v,start_s=v['start_s']+delays[key[0]],end_s=v['end_s']+delays[key[0]])for key,v in new.items()}
            overlap=sum(b-a for a,b,_ in windows(shifted))
            if overlap<minimum_overlap_s-1e-8:continue
            seen.add(signature)
            hints.append(dict(start_delays_s=delays,source=dict(type='numeric_processing_overlap',
                proposal_method='processing_group_release_repair_after_air_retiming',alignment=alignment,
                anchor_origin=candidate_group['origin'],
                source_clock_sha256=source_execution['common_clock']['clock_sha256'],
                selected_tasks={r:dict(task_id=key[1],mode_id=key[2],tool_symbol=new[key]['tool_symbol'],
                    process_start_s=new[key]['start_s'],duration_s=new[key]['duration_s'])for r,key in group.items()},
                predicted_Cmax_s=max(ends[r]+delays[r]for r in ends),predicted_all_robot_processing_s=overlap,
                accepted=False,joint_verified=False,requires_new_all_pair_check=True)))
    hints.sort(key=lambda h:(h['source']['predicted_Cmax_s'],-h['source']['predicted_all_robot_processing_s'],sum(h['start_delays_s'].values())))
    selected=[h for h in hints if h['source']['anchor_origin']=='current_common_processing_window'][:2]
    selected_groups={tuple(sorted((r,v['mode_id'])for r,v in h['source']['selected_tasks'].items()))for h in selected}
    for hint in hints:
        if len(selected)>=maximum_hints:break
        group=tuple(sorted((r,v['mode_id'])for r,v in hint['source']['selected_tasks'].items()))
        if group in selected_groups:continue
        selected.append(hint);selected_groups.add(group)
    return sorted(selected[:maximum_hints],key=lambda h:(h['source']['predicted_Cmax_s'],-h['source']['predicted_all_robot_processing_s']))


def transport_air_static_receipts(changes,source_edges,edge_identity,*,sampling):
    """Reparameterize the same proven sample positions onto a shorter duration.

    The caller binds source_edges to the current CAD, base and clearance inputs.
    Old uniform progress samples cover the identical straight joint segment;
    reducing its duration reduces every time gap and leaves spatial gaps intact.
    This transports only body/self samples, never moving-peer time evidence.
    """
    transported={}
    for change in changes:
        path=change['path']
        if path.get('candidate_kind')!='qualified_same_geometry_air_retiming':continue
        tools=path.get('tool_symbols')or[path['tool_symbol']]*len(path['q7'])
        for i,certificate in enumerate(path['air_timing_certificates']):
            old_dt=certificate['original_duration_s'];new_dt=path['time_s'][i+1]-path['time_s'][i]
            if old_dt<=0 or new_dt<=0 or new_dt>old_dt:continue
            a,b=path['q7'][i:i+2];robot=change['robot_id'];tool=tools[i]
            key=edge_identity(robot,tool,a,b,old_dt);old=source_edges.get(key)
            direction='same'
            if old is None:
                key=edge_identity(robot,tool,b,a,old_dt);old=source_edges.get(key);direction='reverse'
            if not(old and old.get('status')=='passed'and old.get('sampling')==sampling):continue
            n=max(1,ceil(old_dt/sampling['dt_s']),ceil(abs(b[0]-a[0])/sampling['rail_m']),
                *(ceil(abs(y-x)/sampling['joint_rad'])for x,y in zip(a[1:],b[1:])),old.get('transported_subdivisions',1))
            current=edge_identity(robot,tool,a,b,new_dt)
            transported[current]=dict(status='passed',source='same_spatial_segment_reparameterized_current_sampling',
                source_edge_id=key,source_direction=direction,source_receipt=old,
                q7=[a,b],original_duration_s=old_dt,duration_s=new_dt,transported_subdivisions=n,
                sample_progress='all i/n for i=0..n, in source direction or its exact reversal',
                current_max_sample_dt_s=new_dt/n,sampling=dict(sampling),geometry_queries=0,
                peer_time_verified=False,whole_route_accepted=False)
    return transported
