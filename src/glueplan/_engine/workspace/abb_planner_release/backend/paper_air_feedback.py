"""Current-Station two-sided component feedback with one actual query budget."""
from pathlib import Path
from source_contract import input_backend
from time import perf_counter
from math import ceil
from uuid import uuid4
from types import SimpleNamespace
from hashlib import sha256
import gzip,json,os
from paper_cold_modes import user_provider,provider_path,_read,_save
from static_body_self_equivalence import static_edge,qualified_auxiliary_paths


def connector_summary(state):
    """Only scheduling metadata. Retain the full graph for actual expansion."""
    if not state or 'binding' not in state:return None
    reverse=state['search_state']
    forward=state.get('initial_side_search_state') or {}
    request=state.get('initial_side_request') or {}
    pending=bool(state.get('pending_initial_frontiers') or reverse['active'] or reverse['open_ids']
        or reverse['seed_index']<len(state['kernel_request']['seed_frontiers'])
        or forward.get('active') or forward.get('qualification') or forward.get('seed_work')
        or forward.get('open_ids') or forward.get('seed_index',0)<len(request.get('seed_frontiers',[])))
    fields=('profile_id','physical_scene','robot_id','tool_symbol','source_q7','target_q7')
    return dict(binding={k:state['binding'][k] for k in fields},pending=pending,
                exhausted=bool(not pending and forward and request))


def read_connector_summary(path):
    if path.suffix!='.gz':return connector_summary(_read(path))
    with gzip.open(path,'rb') as f:
        return json.loads(f.readline())


def save_checkpoint(path,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    raw=json.dumps(state,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    try:
        with gzip.GzipFile(filename=str(tmp),mode='wb',compresslevel=1,mtime=0) as f:
            f.write(json.dumps(connector_summary(state),allow_nan=False).encode('utf8')+b'\n')
            for start in range(0,len(raw),1048576):
                f.write(raw[start:start+1048576].encode('utf-8'))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        f.readline()
        return json.load(f)


from collections import OrderedDict
_record_index=OrderedDict()


def _matching_records(lines,robot,tool):
    """Index line numbers only. Re-read every matching observation from its actual bytes."""
    digest=sha256(b''.join(lines)).digest()
    cached=_record_index.get(digest)
    if cached is not None:
        last,groups=cached
        return last,(json.loads(lines[i]) for i in groups.get((robot,tool),()))
    groups={};last=0;selected=[]
    for i,line in enumerate(lines):
        row=json.loads(line)
        last=max(last,row['observation_id'])
        group=row['robot_id'],row['tool_symbol']
        groups.setdefault(group,[]).append(i)
        if group==(robot,tool):selected.append(row)
    if len(_record_index)>=256:_record_index.popitem(last=False)
    _record_index[digest]=(last,groups)
    return last,selected


def current_records(path,robot,tool,diagnostic=False):
    records={};sequence=0
    if path.exists():
        with path.open('rb') as f:
            while lines:=f.readlines(1024*1024):
                last,selected=_matching_records(lines,robot,tool)
                sequence=max(sequence,last)
                for row in selected:
                    key=robot,tool,tuple(row['q7'])
                    if diagnostic:
                        if row['status']!='complete':continue
                        key+=tuple(row['pair']),row['body_shift_m']
                    records[key]=row
    return records,sequence


def save_search_result(output,checkpoint_file,driver):
    """A pivot only checks edges. Its reverse-search graph stays immutable."""
    summary=dict(driver)
    state=summary.pop('resume_checkpoint')
    if driver.get('method')!='aperture_pivot':
        # Atomic replacement keeps snapshots of earlier search steps intact.
        save_checkpoint(checkpoint_file,state)
    summary['resume_checkpoint_reference']=None
    if state is not None:
        snapshot=output/'resume_checkpoint.jsonl.gz'
        os.link(checkpoint_file,snapshot)
        raw_digest=sha256()
        with snapshot.open('rb')as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):raw_digest.update(block)
        summary['resume_checkpoint_reference']=dict(file=snapshot.name,
            bytes=snapshot.stat().st_size,sha256=raw_digest.hexdigest())
    _save(output/'search_result.json',summary)


def connected_withdrawals(records,robot,tool,groups,graph):
    """Filter stored waypoint hints against the current physical component."""
    return [v['q7']for v in records if v['robot_id']==robot
            and groups[robot].get(v['tool_symbol'])==groups[robot][tool]
            and graph.component(robot,v['q7'])['contains_initial']]


def connection_witnesses(driver):
    """Read both sources without adding diagnostic rows to resumable search nodes."""
    for expansion in driver.get('expansions',[]):
        direct=expansion.get('direct_to_initial_frontier') or {}
        if direct.get('witness'):yield direct['witness']
        for action in expansion.get('actions',[]):
            proof=action.get('proof') or {}
            if proof.get('witness'):yield proof['witness']
    for trial in (driver.get('pivot')or{}).get('trials',[]):
        if trial.get('failure'):yield trial['failure']


def bridge_transforms(arm,geometry):
    """Memoize rigid transforms for this arm only, never distances or contact tests."""
    from functools import lru_cache
    import numpy as np
    @lru_cache(64)
    def placed(q):
        chain=arm.transforms(np.asarray(q))
        aux=geometry.geometry_module.auxiliary_transforms(chain,np.asarray(q),np.asarray(arm.pivots[1]))
        return dict(zip((p.name for p in geometry.geometry.parts),(*chain,*aux,chain[-1]@arm.mount),strict=True))
    return placed


def connection_callbacks(station,geometry,robot,tool,folder,context,*,
        maximum_queries,wall_s,current_along_qualified,verified_modes,retained_edges,physical_tool_symbols,progress=lambda _:None,budget_started=None,
        regeneration_query_limit=None,regeneration_wall_s=None,needs_generation=lambda _:True,
        protect_missing_along_reserve=False,motion_settings=None):
    """Use one loaded Station for complete poses and finite pair diagnostics."""
    import numpy as np
    from paper_closed_loop_shared import digest
    from paper_cooperative_runtime import edge_key,tool_group
    from curve_mode_planner import _air_edge_durations
    from paper_contact_feedback import make_contact_models
    from retained_air_timing import qualify_retained_air_segment
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    store=station.results_dir/'paper_air_feedback'/context;store.mkdir(parents=True,exist_ok=True)
    point_file=store/'observations.jsonl';pair_file=store/'pair_diagnostics.jsonl'
    model_file=store/'contact_models.json';edge_file=store/'edges.json'
    points,sequence=current_records(point_file,robot,tool)
    pairs,pair_sequence=current_records(pair_file,robot,tool,True)
    models=_read(model_file)if model_file.exists()else[]
    prior_models=[m for m in models if m.get('robot_id')==robot and m.get('tool_symbol')==tool]
    static_edges=_read(edge_file)if edge_file.exists()else{}
    static_sources={key:dict(kind='current_scene_static_edge_file',file=str(edge_file))for key in static_edges}
    local_static=folder.parent.parent/'static_edges.json'
    if local_static.exists():
        local_edges=_read(local_static);static_edges.update(local_edges)
        static_sources.update({key:dict(kind='current_scene_static_edge_file',file=str(local_static))for key in local_edges})
    # The existing packaged cache is qualified by exact physical inputs and
    # base frames, just as in check_selected_static. It is read-only here.
    registered_file=(input_backend()/'paper_algorithm_inputs')/'static_motion_evidence.json'
    registered=_read(registered_file)if registered_file.exists()else{}
    frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],
        e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
        for r,v in station.scenario.profile.to_dict()['robots'].items()}
    registered_edges=(registered.get('edges',{})if registered.get('physical_components')==station.paper_physical_components
        and registered.get('base_frames')==frames else{})
    mode_edges={};mode_sources={};physical_group=tool_group(station,tool)
    for mode in verified_modes:
        if mode['robot_id']!=robot:continue
        proof=mode['static_component']
        if not(proof.get('time_invariant_body_self_available')is True and
            (proof.get('original_25ms_spatial_resolution_sufficient')or proof.get('current_required_sampling_complete'))):continue
        path=mode['process'];qs,ts=path['q7'],path['time_s']
        tools=path.get('tool_symbols')or[mode['tool_symbol']]*len(qs)
        for index,(qa,qb,ta,tb)in enumerate(zip(qs,qs[1:],ts,ts[1:])):
            if tool_group(station,tools[index])!=physical_group:continue
            identity=edge_key(robot,physical_group,qa,qb,tb-ta)
            mode_edges[identity]=dict(status='passed',source='current_mode_identical_process_edge',
                mode_id=mode['mode_id'],original_edge_index=index,proof=proof,
                sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004))
            mode_sources[identity]=dict(kind='current_pool_qualified_process',mode_id=mode['mode_id'],
                original_edge_index=index,source_task_reference=mode['source_task_reference'])
    arm=geometry.arm(robot,tool);limits=np.vstack((arm.rail_bounds,arm.limits_rad))
    config=_read(station.root/'station_config.json')
    if motion_settings is not None:
        config['planning_rail_speed_limit_m_s']=min(config['planning_rail_speed_limit_m_s'],motion_settings['rail_speed_m_s'])
        config['air_tcp_speed_limit_m_s']=min(config['air_tcp_speed_limit_m_s'],motion_settings['air_speed_m_s'])
    speeds=np.r_[config['planning_rail_speed_limit_m_s'],np.deg2rad(config['planning_joint_speed_limits_deg_s'])]
    resolution=np.asarray([.004,*([.01]*6)])
    began=perf_counter()if budget_started is None else budget_started
    counts=dict(complete_states=0,pair_distance=0,pair_contact=0,
        reused_states=0,reused_pair_diagnostics=0,reused_static_edges=0,
        reused_static_endpoint_states=0,
        timing_function_evaluations=0,retained_timings_qualified=0,retained_timings_retimed=0);checked={};retained=[];last=began
    def passed_static_reference(a,b,duration):
        identity=edge_key(robot,physical_group,a.tolist(),b.tolist(),duration)
        cached=static_edges.get(identity);origin=static_sources.get(identity,dict(kind='current_scene_static_edge_file',file=str(edge_file)))
        if not(cached and cached.get('status')=='passed'and cached.get('physical_scene')==context):
            cached=registered_edges.get(identity)or static_edge(station,registered_file,registered,robot,identity)
            origin=dict(kind='bound_registered_static_motion_evidence',file=str(registered_file))
        if not(cached and cached.get('status')=='passed'):
            cached=mode_edges.get(identity);origin=mode_sources.get(identity)
        if(cached and cached.get('status')=='passed'and
            cached.get('sampling')==dict(dt_s=.025,joint_rad=.01,rail_m=.004)and
            np.all(a>=limits[:,0])and np.all(a<=limits[:,1])and
            np.all(b>=limits[:,0])and np.all(b<=limits[:,1])):
            return dict(source=origin,edge_key=identity,direction='same',receipt=cached)
        return None
    # Graph membership supplies candidate endpoints, never a clear verdict.
    # Only the existing same-direction, scene-bound static lookup may qualify one.
    allowed_tools=set(physical_tool_symbols)
    if tool not in allowed_tools:raise ValueError('Current physical tool group is required')
    endpoint_candidates={};endpoint_evidence={};endpoint_reuse=[];endpoint_seen=set()
    for retained_edge in retained_edges:
        if retained_edge['robot_id']!=robot or not all(t in allowed_tools for t in retained_edge['tool_symbols']):continue
        qs=np.asarray(retained_edge['q7'],float);ts=np.asarray(retained_edge['time_s'],float)
        if qs.shape!=(2,7)or ts.shape!=(2,)or not np.isfinite(qs).all()or not np.isfinite(ts).all():continue
        if not all(tool_group(station,t)==physical_group for t in retained_edge['tool_symbols']):continue
        duration=float(ts[1]-ts[0])
        if duration<=0.:continue
        for alpha,index in ((0.,0),(1.,1)):
            endpoint_candidates.setdefault(tuple(qs[index]),[]).append((qs[0],qs[1],duration,alpha))
    def endpoint_reference(q):
        key=tuple(q)
        if key in endpoint_evidence:return endpoint_evidence[key]
        for a,b,duration,alpha in endpoint_candidates.get(key,()):
            source=passed_static_reference(a,b,duration)
            if source is None:continue
            reference=dict(robot_id=robot,physical_scene=context,q7=list(q),alpha=alpha,
                source_q7=a.tolist(),target_q7=b.tolist(),source_static_reference=source,
                geometry_evidence_scope='time_invariant_body_and_self_only')
            endpoint_evidence[key]=reference;return reference
        return None
    def observation_reference(row):
        if not(row.get('valid')is True and row.get('physical_scene')==context
            and row.get('robot_id')==robot and row.get('tool_symbol')==tool):
            raise ValueError('A valid current body/self sample reference is required')
        if row.get('observation_id')is not None and row.get('observation_file'):
            return dict(observation_id=row['observation_id'],observation_file=row['observation_file'])
        reference=row.get('static_endpoint_reference')
        if reference is not None and reference is endpoint_evidence.get(tuple(row['q7'])):
            return dict(static_endpoint_reference=reference)
        raise ValueError('A sample needs an actual observation or an internally bound static endpoint')
    def new_queries():return counts['complete_states']+counts['pair_distance']+counts['pair_contact']
    reservation=dict(actual_counterexample_seen=False,unhandled_counterexample_seen=False,soft_limit_crossed=False,
        returned_to_pending_bridge=False,regeneration_handoff_due=False,active_edge=None,
        search_started_after_wall_s=None,search_wall_s=0.,
        missing_along_reserve_protected=bool(protect_missing_along_reserve),
        current_along_qualified=bool(current_along_qualified),verified_metric_progress_this_call=False,metric_progress_event=None)
    def has_actual_counterexample(row):
        return (row.get('valid')is False and row.get('observation_id')is not None
            and bool(row.get('pair'))and row.get('physical_scene')==context)
    def note_counterexample(row):
        if has_actual_counterexample(row):
            reservation['actual_counterexample_seen']=True
            if needs_generation(row):reservation['unhandled_counterexample_seen']=True
    def budget():
        elapsed=perf_counter()-began
        if new_queries()>=maximum_queries or elapsed>=wall_s:return False
        search_started=reservation['search_started_after_wall_s']
        search_elapsed=0. if search_started is None else elapsed-search_started
        crossed=((regeneration_query_limit is not None and new_queries()>=regeneration_query_limit)
            or(regeneration_wall_s is not None and search_elapsed>=regeneration_wall_s))
        if crossed:
            reservation['soft_limit_crossed']=True
            if protect_missing_along_reserve:
                reservation.update(regeneration_handoff_due=True,regeneration_handoff_reason='missing_along_budget_reserved')
                return False
            if reservation['unhandled_counterexample_seen']and not(reservation['current_along_qualified']and reservation['verified_metric_progress_this_call']):
                reservation['regeneration_handoff_due']=True
                return False
            if not reservation['returned_to_pending_bridge']:
                reservation.update(returned_to_pending_bridge=True,returned_at_wall_s=elapsed,
                    returned_at_new_queries=new_queries(),returned_at_active_edge=dict(reservation['active_edge'])if reservation['active_edge']else None)
                progress(dict(stage='bridge_reserve_returned',completed=new_queries(),total=maximum_queries,
                    message=('本轮已有真实连接进展，继续使用剩余预算检查连接'if reservation['current_along_qualified']and reservation['verified_metric_progress_this_call']
                        else'本轮无需重复生成入口，继续使用剩余预算检查连接'),reservation=dict(reservation)))
        if reservation['search_started_after_wall_s']is None:
            reservation['search_started_after_wall_s']=elapsed
        return True
    def observe(q,*,cached_only=False):
        nonlocal sequence,last
        q=list(map(float,q));key=robot,tool,tuple(q)
        if key in points:
            counts['reused_states']+=1;row=points[key]
            note_counterexample(row)
            return row
        reference=endpoint_reference(q)
        if reference is not None:
            counts['reused_static_endpoint_states']+=1
            if tuple(q)not in endpoint_seen:
                endpoint_seen.add(tuple(q));endpoint_reuse.append(reference)
            return dict(valid=True,robot_id=robot,tool_symbol=tool,q7=q,physical_scene=context,
                static_endpoint_reference=reference,geometry_evidence_scope='time_invariant_body_and_self_only')
        if cached_only:return None
        if not budget():return dict(valid=False,q7=q,reason='budget_pending')
        if np.any(np.asarray(q)<limits[:,0])or np.any(np.asarray(q)>limits[:,1]):
            return dict(valid=False,q7=q,reason='registered_axis_limit')
        query_began=perf_counter()
        raw=geometry.check_static(robot,tool,q);counts['complete_states']+=1;sequence+=1
        query_wall_s=perf_counter()-query_began
        pair=raw['limiting_self_parts']if raw['self_lower_bound_m']<.001 else next(
            (x['pair']for x in raw['body_scenarios']if x['lower_bound_m']<.001 or x['status']!='separated'),None)
        row=dict(raw,pair=pair,observation_id=sequence,observation_file=str(point_file),physical_scene=context,complete_state_wall_s=query_wall_s)
        points[key]=row
        note_counterexample(row)
        with point_file.open('a',encoding='utf-8')as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
        if perf_counter()-last>=5.:
            progress(dict(stage='air_component_feedback',completed=new_queries(),total=maximum_queries,
                message=f"{robot}：完整姿态{counts['complete_states']}，部件诊断{counts['pair_distance']+counts['pair_contact']}，复用{counts['reused_states']}"));last=perf_counter()
        return row
    def diagnose(q,pair,shift,contacts):
        nonlocal pair_sequence
        key=robot,tool,tuple(q),tuple(pair),float(shift);old=pairs.get(key)
        if old is not None and(old['distance_m']>0. or old['contacts']or not contacts):
            counts['reused_pair_diagnostics']+=1;return old
        def account(kind):counts[kind]+=1
        row=geometry.pair_surface_observation(robot,tool,q,pair,body_shift_m=shift,
            contacts=contacts,budget_available=budget,on_query=account)
        if row.get('actual_query_kinds'):
            pair_sequence+=1;row.update(observation_id=pair_sequence,observation_file=str(pair_file),physical_scene=context)
            with pair_file.open('a',encoding='utf-8')as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
        if row['status']=='complete':pairs[key]=row
        return row
    def edge_check(first,last_q,*,preserved_duration_s=None,source_timing_certificate=None,
                   source_fraction=None,source_segment=None,retained_timing_request=None):
        a,b=np.asarray(first,float),np.asarray(last_q,float)
        qualification=None;retained_timing=None
        if preserved_duration_s is None and retained_timing_request is not None:
            source_times=np.asarray(retained_timing_request['source_time_s'],float)
            source_q=np.asarray(retained_timing_request['source_segment_q7'],float)
            if(source_times.shape!=(2,)or not np.isfinite(source_times).all()or source_times[1]<=source_times[0]
                or source_q.shape!=(2,7)or not np.array_equal(source_q,np.asarray([a,b]))):
                raise ValueError('Retained timing request changed its real directed source segment')
            if not budget():return dict(valid=False,reason='budget_pending',duration_s=0.)
            source_duration=float(source_times[1]-source_times[0])
            qualification=qualify_retained_air_segment(arm,a,b,source_duration,robot_id=robot,tool_symbol=tool,
                rail_speed_m_s=float(speeds[0]),joint_speed_limits_rad_s=speeds[1:],
                air_tcp_speed_limit_m_s=float(config['air_tcp_speed_limit_m_s']),budget_available=budget)
            counts['timing_function_evaluations']+=qualification.get('evaluation_count',0)
            if not budget():
                return dict(valid=False,reason='budget_pending',duration_s=0.,
                    retained_timing_request=retained_timing_request,timing_qualification=qualification)
            if qualification['certified']is True and qualification['status']=='certified':
                counts['retained_timings_qualified']+=1
                retained_timing=dict(schema='current_qualified_retained_air_duration/v1',duration_s=source_duration,
                    source_segment=[a.tolist(),b.tolist()],source_time_s=source_times.tolist(),
                    source_timing_request=retained_timing_request,current_speed_qualification=qualification,
                    physical_scene=context,geometry_acceptance_inherited=False)
            else:counts['retained_timings_retimed']+=1
        if preserved_duration_s is None:
            if retained_timing is not None:
                duration=retained_timing['duration_s'];timing=retained_timing
            else:
                duration=float(_air_edge_durations([a,b],arm,speeds[1:],speeds[0],config['air_tcp_speed_limit_m_s'])[0])
                timing=dict(schema='current_station_air_duration/v1',method='curve_mode_planner._air_edge_durations',
                    duration_s=duration,source_segment=[a.tolist(),b.tolist()],axis_speeds=speeds.tolist(),
                    air_tcp_speed_m_s=config['air_tcp_speed_limit_m_s'],physical_scene=context)
                if qualification is not None:
                    timing.update(source_timing_request=retained_timing_request,current_speed_qualification=qualification,
                        source_duration_retained=False)
        else:
            if source_timing_certificate is None or source_segment is None or not 0.<source_fraction<=1.:
                raise ValueError('A retained time slice requires its actual parent segment')
            pa,pb=map(np.asarray,source_segment)
            if not np.array_equal(a,pa)or np.max(abs(b-(pa+(pb-pa)*source_fraction)))>1e-14:
                raise ValueError('Retained time slice does not follow its actual parent')
            duration=float(preserved_duration_s)
            if abs(duration-source_timing_certificate['duration_s']*source_fraction)>1e-12:
                raise ValueError('Retained duration changed parent linear velocity')
            if source_fraction==1. and np.array_equal(b,pb)and duration==source_timing_certificate['duration_s']:
                timing=source_timing_certificate
            else:
                timing=dict(schema='current_station_linear_time_slice/v1',duration_s=duration,
                    source_certificate=source_timing_certificate,source_segment=source_segment,
                    source_alpha_end=source_fraction,actual_parent_time_slice_retained=True,geometry_acceptance_inherited=False)
        key=(tuple(a),tuple(b),duration)
        if key in checked:return checked[key]
        delta=abs(b-a);n=max(1,ceil(duration/.025),ceil(delta[0]/.004),ceil(float(delta[1:].max())/.01))
        # Same-direction, same required sample positions only. These receipts
        # certify static body/self clearance, never a clock or peer motion.
        source_static_reference=passed_static_reference(a,b,duration)
        if source_static_reference is not None:
            answer=dict(valid=True,duration_s=duration,subdivisions=n,timing_certificate=timing,
                source_static_reference=source_static_reference,
                geometry_evidence_scope='time_invariant_body_and_self_only',
                sample_set_binding='exact directed endpoints and required subdivisions; duration checked for the current motion')
            counts['reused_static_edges']+=1
            retained.append(dict(q7=[a.tolist(),b.tolist()],time_s=[0.,duration],receipt=answer))
            checked[key]=answer
            return answer
        rows={};bad=None
        reservation['active_edge']=dict(source_q7=a.tolist(),target_q7=b.tolist(),duration_s=duration,subdivisions=n)
        def at(i,*,cached_only=False):
            reservation['active_edge']['sample_index']=i
            if i not in rows:
                row=observe(a.tolist()if i==0 else b.tolist()if i==n else(a+(b-a)*(i/n)).tolist(),cached_only=cached_only)
                if row is not None:rows[i]=row
            return rows.get(i)
        from sdk_air_shortcut import verification_sample_indices
        for i in verification_sample_indices(n,priority_fractions=reservation.get('failure_fractions',())):
            row=at(i)
            if not row['valid']:bad=row;break
        answer=dict(valid=bad is None,duration_s=duration,subdivisions=n,timing_certificate=timing)
        if bad:
            # An observed collision is already a decision, irrespective of
            # how far the source-connected positive prefix has been sampled.
            confirmed=(bad if has_actual_counterexample(bad)and
                bad.get('robot_id')==robot and bad.get('tool_symbol')==tool else None)
            first_bad=min(i for i,row in rows.items()if not row['valid']);safe=-1;first_unknown=None
            reservation['failure_fractions']=[*reservation.get('failure_fractions',()),first_bad/n][-8:]
            for i in range(first_bad+1):
                row=at(i,cached_only=confirmed is not None)
                if row is None:first_unknown=i;break
                if not row['valid']:
                    if has_actual_counterexample(row):confirmed=row
                    bad=row;break
                safe=i
            if confirmed is not None:
                bad=confirmed
                answer['confirmed_collision_witness']=confirmed
                answer['source_prefix_sampling']=dict(
                    status='existing_contiguous_positive_samples_only',
                    first_unverified_sample_index=first_unknown,
                    unverified_samples_inherit_no_clearance=True,
                    collision_decision_independent_of_prefix_completion=True)
            answer.update(witness=bad,reason=bad.get('reason','body_or_self_clearance'),sampled_source_contiguous_prefix_end_index=safe)
            if safe>0:
                alpha=safe/n
                answer['continuous_safe_prefix']=dict(q7=(a+(b-a)*alpha).tolist(),alpha=alpha,
                    parent_source_q7=a.tolist(),parent_target_q7=b.tolist(),parent_duration_s=duration,
                    preserved_duration_s=duration*alpha,source_timing_certificate=timing,
                    prior_observation_references=[dict(alpha=i/n,**observation_reference(rows[i]))
                        for i in range(safe+1)],requires_complete_resampling=True)
                # Retain individually qualified contiguous samples with actual
                # observation or bound endpoint references and parent times.
                observed=[rows[i]for i in range(safe+1)]
                qs=[r['q7']for r in observed];ts=[duration*(i/n)for i in range(safe+1)]
                dq=abs(np.diff(np.asarray(qs),axis=0));dt=np.diff(ts)
                qualified=all(r['valid']and r.get('physical_scene')==context
                    and r.get('robot_id')==robot and r.get('tool_symbol')==tool
                    and bool(observation_reference(r))for r in observed)
                if qualified and np.all(dt>0.)and np.all(dt<=.025)and np.all(dq[:,0]<=.004)and np.all(dq[:,1:]<=.01):
                    refs=[dict(alpha=i/safe,**observation_reference(r))for i,r in enumerate(observed)]
                    prefix_timing=dict(schema='current_station_linear_time_slice/v1',duration_s=ts[-1],
                        source_certificate=timing,source_segment=[a.tolist(),b.tolist()],source_alpha_end=alpha,
                        actual_parent_time_slice_retained=True,geometry_acceptance_inherited=False,
                        original_parent_subdivisions=n,original_parent_sample_indices=list(range(safe+1)))
                    proof=dict(valid=True,duration_s=ts[-1],subdivisions=safe,timing_certificate=prefix_timing,
                        observations=refs,sampled_q7=qs,sampled_time_s=ts,
                        parent_edge_valid=False,only_contiguous_valid_source_samples=True)
                    retained.append(dict(q7=qs,time_s=ts,receipt=proof))
                    checked[tuple(qs[0]),tuple(qs[-1]),ts[-1]]=proof
                    for j in range(safe):
                        static_edges[edge_key(robot,tool_group(station,tool),qs[j],qs[j+1],ts[j+1]-ts[j])]=dict(
                            status='passed',source='desktop_actual_contiguous_sampled_prefix',
                            observation_references=[dict(refs[j],alpha=0.),dict(refs[j+1],alpha=1.)],required_subdivisions=1,
                            original_parent_sample_indices=[j,j+1],parent_timing_certificate=prefix_timing,
                            sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004),physical_scene=context)
                    answer['continuous_safe_prefix'].update(requires_complete_resampling=False,
                        complete_sampled_prefix_retained=True,verified_sampled_path=dict(q7=qs,time_s=ts,receipt=proof))
        else:
            answer['observations']=[dict(alpha=i/n,**observation_reference(rows[i]))for i in range(n+1)]
            retained.append(dict(q7=[a.tolist(),b.tolist()],time_s=[0.,duration],receipt=answer))
            static_edges[edge_key(robot,tool_group(station,tool),a.tolist(),b.tolist(),duration)]=dict(
                status='passed',source='desktop_actual_multifront_feedback',observation_file=str(point_file),
                observation_references=answer['observations'],
                sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004),physical_scene=context)
        if answer.get('reason')!='budget_pending':checked[key]=answer
        return answer
    def contact_models(witness):
        found=make_contact_models(witness,diagnose=diagnose,
            valid_observations=[r for(rid,t,_),r in points.items()if rid==robot and t==tool and r['valid']],
            axis_resolution=resolution,required_separation_m=.001+geometry.geometry_module.NUMERICAL_GUARD_M+1e-7)
        for row in found:row.update(robot_id=robot,tool_symbol=tool,physical_scene=context)
        models.extend(found);return found
    def persist():
        _save(model_file,models);_save(edge_file,static_edges);_save(local_static,static_edges)
    return SimpleNamespace(observe=observe,edge_check=edge_check,diagnose=diagnose,
        contact_models=contact_models,budget=budget,limits=limits,speeds=speeds,resolution=resolution,
        retained=retained,retained_contact_models=prior_models,counts=counts,new_queries=new_queries,local_transforms=bridge_transforms(arm,geometry),
        persist=persist,point_file=point_file,pair_file=pair_file,started=began,
        physical_scene=context,reservation=reservation,static_endpoint_references=endpoint_reuse,
        part_transforms_at=lambda q,pair,shift:geometry.transforms_at(robot,tool,q,pair,body_shift_m=shift),
        tcp_at=lambda q:arm.process_point(q)[0],air_speed_m_s=config['air_tcp_speed_limit_m_s'])


def _physical_tool_groups(station,geometry,robot):
    import numpy as np
    from paper_closed_loop_shared import digest
    mount=_read(station.root/'cad/tool_mount.json');groups={}
    actual_mesh=(station.root/'cad'/mount['mesh']).resolve()
    loaded=station.paper_physical_components['loaded_geometry_assets']
    # The identity keys are logical workspace-relative paths, including when
    # a read-only workcell is mounted through a symbolic link.
    mesh_sha=loaded[(Path(station.root.name)/'cad'/mount['mesh']).as_posix()]
    for tool,variant in station.tool_variants.items():
        effective=dict(mount,**variant)
        if(station.root/'cad'/effective['mesh']).resolve()!=actual_mesh:continue
        arm=geometry.arm(robot,tool)
        values={name:np.asarray(getattr(arm,name)).tolist()for name in('base_zero','pivots','axes','mount')}
        groups[tool]=digest(dict(actual_mesh_sha256=mesh_sha,
            effective_mount=effective['zero_tool_to_robot_matrix'],kinematic_placement=values))
    return groups


def recover_air_connection(arm,initial_points,targets,callbacks,*,limit=5,resume=None):
    """Search the qualified component; edge_check alone can publish a connection."""
    import numpy as np
    from curve_mode_planner import _air_edge_durations
    from paper_contact_feedback import air_anchors,checked_air_bridge
    trials=[]
    def gap(model,q):
        pair=model['pair']
        transforms=callbacks.local_transforms(tuple(q))
        def point(name,p):
            T=np.asarray(transforms[name])
            return T[:3,:3]@p+T[:3,3]
        a=point(pair[0],model['local_point_a'])
        b=(np.asarray(model['body_point_world'])+[0.,model['body_shift_m'],0.] if model['local_point_b'] is None
           else point(pair[1],model['local_point_b']))
        return np.dot(a-b,model['normal_world'])
    def divisions(x,y):
        dt=_air_edge_durations([x,y],arm,callbacks.speeds[1:],callbacks.speeds[0],callbacks.air_speed_m_s)[0]
        return max(2,ceil(dt/.005),ceil(np.max(abs(np.subtract(x,y))/callbacks.resolution*4)))
    choices=list(air_anchors({'initial':initial_points},targets,callbacks.resolution,limit))
    skip=None
    if resume:
        # A resume point is only an ordering hint. Reuse neither an old path nor a pass flag.
        skip=next((k for k,(_,i,j,d) in enumerate(choices)
                   if list(initial_points[i])==resume['anchor'] and list(targets[j])==resume['target']),None)
    for k,(_,i,j,d) in enumerate(choices):
        if skip is not None and k<skip:continue
        for reverse in (True,False):
            if skip==k and reverse and not resume['reverse']:continue
            cursor=dict(anchor=list(initial_points[i]),target=list(targets[j]),reverse=reverse)
            if not callbacks.budget():return dict(status='pending',trials=trials,cursor=cursor)
            result=checked_air_bridge(initial_points[i],targets[j],reverse=reverse,
                subdivisions=divisions,planning_gap_m=.0018,repair_gap_m=.002,
                bounds=callbacks.limits,axis_resolution=callbacks.resolution,observe=callbacks.observe,
                diagnose=callbacks.contact_models,gap_at=gap,budget_available=callbacks.budget)
            trial=dict(result,reverse=reverse,scaled_distance=d,checked_edges=0,
                       anchor=initial_points[i],target=targets[j])
            trials.append(trial)
            if result['status']=='search_budget_pending' or not callbacks.budget():
                return dict(status='pending',trials=trials,cursor=cursor)
            if result['status']!='static_pass':continue
            for x,y in zip(result['q7'],result['q7'][1:]):
                proof=callbacks.edge_check(x,y)
                if not proof['valid']:
                    if proof.get('reason')=='budget_pending':return dict(status='pending',trials=trials,cursor=cursor)
                    trial['status']='edge_rejected'
                    break
                trial['checked_edges']+=1
            else:
                if trial['checked_edges']:return dict(status='checked',trials=trials)
    return dict(status='exhausted',trials=trials)


def retained_initial_frontiers(station,graph,request,callbacks,modes,published_paths,old,component_id,*,maximum_frontiers=12,existing_frontiers=(),bridge_points=None):
    """Select finite actual endpoints with a current qualified initial prefix."""
    import numpy as np
    from retained_air_graph import RetainedAirGraph
    from paper_cooperative_runtime import edge_key,tool_group
    from paper_closed_loop_shared import digest
    cache_file=(input_backend()/'paper_algorithm_inputs')/'static_motion_evidence.json'
    cache=_read(cache_file)if cache_file.is_file()else None
    frames={r:dict(world_from_base_zero_m=p['world_from_base_zero_m'],e1_world_displacement_per_m=p['e1_world_displacement_per_m'])
        for r,p in station.scenario.profile.to_dict()['robots'].items()}
    edge_proofs=(cache['edges']if cache is not None and cache.get('physical_components')==station.paper_physical_components and cache.get('base_frames')==frames else{})
    local=callbacks.point_file.parent/'edges.json'
    edge_proofs=dict(edge_proofs,**(_read(local)if local.exists()else{}))
    path_proofs={p['air_path_id']:dict(kind='current_published_motion',**p['source'])for p in published_paths}
    for m in modes:
        proof=m['static_component']
        if proof.get('time_invariant_body_self_available')and(proof.get('current_required_sampling_complete')or proof.get('original_25ms_spatial_resolution_sufficient')):
            path_proofs[m['mode_id']]=dict(kind='current_qualified_process',mode_id=m['mode_id'],static_component=proof)
    current_processes={m['mode_id']:m for m in modes}
    process_projections={'process_air:'+m['mode_id']:m for m in old.get('modes',[])if m.get('body_self_verified')is True}
    for p in old.get('paths',[]):
        if p.get('body_self_verified')and p.get('static_component',{}).get('current_required_sampling_complete'):
            path_proofs[p['air_path_id']]=dict(kind='current_user_checked_motion',static_component=p['static_component'])
            continue
        original=process_projections.get(p['air_path_id'])
        if original is None:continue
        mode_id='mode:'+digest(dict(task=original['task_id'],robot=original['robot_id'],
            profile=station.scenario.profile.profile_id,process=original['process']))[:32]
        current=current_processes.get(mode_id)
        if(current is None or mode_id not in path_proofs or current.get('source_provider')!='user_generated'
            or any(current[k]!=original[k]for k in('task_id','robot_id','tool_symbol','process','static_component'))
            or p['robot_id']!=original['robot_id']or p['tool_symbol']!=original['tool_symbol']
            or p.get('tool_symbols')!=[original['tool_symbol']]*len(original['process']['q7'])
            or any(p.get(k)!=v for k,v in original['process'].items())or p.get('static_component')!=original['static_component']):continue
        path_proofs[p['air_path_id']]=dict(kind='current_identical_process_air',mode_id=mode_id,
            source_mode_id=original['mode_id'],static_component=current['static_component'])
    qualified=[];omitted=0
    for edge in graph.edges:
        proof=path_proofs.get(edge.get('source_path_id'))
        if proof is None:
            qa,qb=edge['q7'];dt=edge['time_s'][-1]-edge['time_s'][0]
            group=tool_group(station,edge['tool_symbols'][0])
            forward=edge_key(edge['robot_id'],group,qa,qb,dt);reverse=edge_key(edge['robot_id'],group,qb,qa,dt)
            found=(edge_proofs.get(forward)or edge_proofs.get(reverse)or
                (static_edge(station,cache_file,cache,edge['robot_id'],forward)if cache is not None else None)or
                (static_edge(station,cache_file,cache,edge['robot_id'],reverse)if cache is not None else None))
            if found and found.get('status')=='passed':proof=dict(kind='current_static_edge',receipt=found)
        if proof is None:omitted+=1;continue
        qualified.append(dict(edge,frontier_static_evidence=proof))
    eligible=RetainedAirGraph(qualified)
    from heapq import heappush,heappop
    adjacency=eligible.graphs.get(request['robot_id'],{})
    def costs(start):
        start=tuple(start);distance={start:0.};queue=[(0.,start)]
        while queue:
            value,q=heappop(queue)
            if value!=distance[q]:continue
            for nxt,(duration,_,_)in adjacency.get(q,{}).items():
                new=value+duration
                if new<distance.get(nxt,float('inf')):
                    distance[nxt]=new;heappush(queue,(new,nxt))
        return distance
    source_costs=costs(request['source_q7']);targets=np.asarray(sorted(costs(request['target_q7'])))
    if bridge_points is not None:
        bridge_points.extend(list(q) for q in sorted(source_costs) if q!=tuple(request['source_q7']))
        if maximum_frontiers==0:return [],{}
    target_tcp=np.asarray([callbacks.tcp_at(q)for q in targets])
    failure_counts=old.get('frontier_failure_counts',{})
    rows=[]
    for q,cost in sorted(source_costs.items()):
        key=digest([component_id,list(q)])
        axis=float(np.min(np.max(abs(targets-np.asarray(q))/callbacks.speeds,axis=1)))
        tcp=float(np.min(np.linalg.norm(target_tcp-callbacks.tcp_at(q),axis=1)))
        rows.append(dict(q7=list(q),axis_motion_time_lower_bound_s=axis,tcp_distance_m=tcp,
            actual_initial_path_cost_s=cost,scoped_frontier_key=key,prior_failed_expansions=failure_counts.get(key,0)))
    def ranking(row,lane):
        axis=row['axis_motion_time_lower_bound_s'];tcp=row['tcp_distance_m']/callbacks.air_speed_m_s
        return(row['prior_failed_expansions'],axis if lane=='axis'else tcp,
            row['actual_initial_path_cost_s'],tcp if lane=='axis'else axis,tuple(row['q7']))
    lanes={lane:sorted(rows,key=lambda r:ranking(r,lane))for lane in('axis','TCP')}
    initial=list(request['source_q7'])
    selected=[];keepers=[r['q7']for r in existing_frontiers]or[initial]
    slots=min(4,max(0,maximum_frontiers-len(existing_frontiers)))if existing_frontiers else max(0,maximum_frontiers-1)
    for i in range(slots):
        lane=('axis','TCP')[i%2]
        row=next((r for r in lanes[lane]if not any(
            np.max(abs(np.asarray(r['q7'])-q)/callbacks.resolution)<3. for q in keepers)),None)
        if row is None:continue
        prefix=eligible.connect(dict(request,target_q7=row['q7'],target_tool_symbol=request['source_tool_symbol']))['static_components'][0]
        selected.append(dict(q7=row['q7'],registered_initial_path=prefix,
            source_reference=dict(kind='qualified_retained_initial_component_endpoint',component_id=component_id,
                selection_lane=lane,**{k:v for k,v in row.items()if k!='q7'})))
        keepers.append(row['q7'])
    if not existing_frontiers:
        selected.append(dict(q7=initial,registered_initial_path=dict(q7=[initial],time_s=[0.],
            tool_symbols=[request['source_tool_symbol']],source_slices=[]),
            source_reference=dict(kind='registered_initial',scenario_id=station.scenario.scenario_id,
                scoped_frontier_key=digest([component_id,initial]))))
    return selected,dict(whole_graph_edge_count=len(graph.edges),qualified_edge_count=len(qualified),
        omitted_unqualified_edge_count=omitted,candidate_endpoint_count=len(rows),target_component_node_count=len(targets),
        retained_frontier_count=len(existing_frontiers),selected_frontier_count=len(selected),
        maximum_frontiers=maximum_frontiers,actual_axis_speeds=callbacks.speeds.tolist(),
        selection='alternating axis/TCP lists over all qualified source nodes; scoped failures, lane distance, actual prefix duration, other distance, seven-axis diversity',
        no_manual_q_or_research_directory_seeds=True)


def prefer_finishing_mode(ranked, selected, last_mode):
    """Keep one near-complete alternative within two visits of its same-task peers."""
    if not last_mode:return selected
    for row in ranked:
        mode=row[4]
        if (mode['mode_id']==last_mode and mode['task_id']==selected[4]['task_id']
                and row[2]<=selected[2] and row[0]<selected[0]+2):
            return row
    return selected


def generate_connection_feedback(station,result,folder,geometry,progress=lambda _:None,*,
        current_along_mode_ids,maximum_queries=600,wall_s=120.,regeneration_query_limit=None,regeneration_wall_s=None,
        protect_missing_along_reserve=False):
    began=perf_counter()
    soft_wall_accounting='soft wall starts at first serviceable budget check and stops at component return; preparation and serialization remain charged to the original hard wall'
    import numpy as np
    from paper_closed_loop_shared import _pool,digest
    from current_verified_playback import CurrentVerifiedPlayback
    from prepare_bidirectional_bridge_requests import build_graph
    from retained_air_graph import RetainedAirGraph
    from component_connection_feedback import plan_component_connection,FRONTIER_SERVICE_POLICY,COLLISION_FEEDBACK_POLICY
    from prepare_frontier_inputs import TARGET_SEED_POLICY
    from paper_cooperative_runtime import counterexample_identity
    phase_wall_s={};phase_began=perf_counter();old=user_provider(station)
    modes,transfers,_,_,binding,_,_=_pool(station,user_generated_provider=old);profile=station.scenario.profile.to_dict()
    phase_wall_s['provider_pool_prepare_s']=perf_counter()-phase_began;phase_began=perf_counter()
    wanted=set(result['unresolved_task_ids'])-set(binding['deferred_task_ids'])
    auxiliary_file=(input_backend()/'paper_algorithm_inputs')/'auxiliary_air_paths.json'
    auxiliary=_read(auxiliary_file)if auxiliary_file.is_file()else None
    paths=qualified_auxiliary_paths(station,auxiliary_file,auxiliary)
    published_paths=CurrentVerifiedPlayback(station).air_paths()
    paths=[*paths,*transfers,*published_paths,*old.get('paths',[]),
        *(dict(robot_id=m['robot_id'],tool_symbol=m['tool_symbol'],**m['process'],air_path_id=m['mode_id'])for m in modes)]
    tool_groups={r:_physical_tool_groups(station,geometry,r)for r in profile['robots']}
    graphs={};limits={};tasks={}
    services={r:{g:dict(counts)for g,counts in groups.items()}
        for r,groups in old.get('connection_service_counts',{}).items()}
    for rid in profile['robots']:
        arm=geometry.arm(rid,profile['robots'][rid]['source_initial_tool_symbol'])
        limits[rid]=np.vstack((arm.rail_bounds,arm.limits_rad))
        for group in set(tool_groups[rid].values()):
            selected=[]
            for path in paths:
                if path['robot_id']!=rid:continue
                symbols=path.get('tool_symbols',[path.get('tool_symbol')]*len(path['q7']))
                if all(tool_groups[rid].get(t)==group for t in symbols):selected.append(path)
            _,edges=build_graph(selected)
            edges=[e for e in edges if np.all(np.asarray(e['q7'])>=limits[rid][:,0])and np.all(np.asarray(e['q7'])<=limits[rid][:,1])]
            graph=RetainedAirGraph(edges)
            graph.configure_tasks([dict(task_id=m['task_id'],robot_id=rid,mode_id=m['mode_id'],
                process_first_q7=m['process']['q7'][0],process_last_q7=m['process']['q7'][-1])for m in modes
                if m['robot_id']==rid and tool_groups[rid].get(m['tool_symbol'])==group],
                {rid:dict(q7=profile['robots'][rid]['initial_q7'])})
            graphs[rid,group]=graph
    target_robot=result.get('connection_target_robot')
    def covered():
        return set().union(*(g.component(r,profile['robots'][r]['initial_q7'])['task_ids']
            for(r,_),g in graphs.items() if target_robot is None or r==target_robot))
    before=covered();components={}
    for mode in modes:
        rid,tool=mode['robot_id'],mode['tool_symbol'];group=tool_groups[rid].get(tool)
        if target_robot is not None and rid!=target_robot:continue
        if mode['task_id']not in wanted or group is None:continue
        graph=graphs[rid,group];component=graph.component(rid,mode['process']['q7'][0])
        if not component['contains_initial']:components.setdefault((rid,group,component['key']),(mode,component,graph))
    ranked=[]
    for mode,c,graph in components.values():
        key=digest([mode['robot_id'],c['key']])
        counts=services.get(mode['robot_id'],{}).get(tool_groups[mode['robot_id']][mode['tool_symbol']],{})
        visits=[counts.get(task,0)for task in c['task_ids']]
        ranked.append((min(visits),sum(visits)/len(visits),-len(c['task_ids']-before),key,mode,c,graph))
    if not ranked:return dict(status='no_disconnected_existing_mode',graph_added_edge_count=0,initial_connected_task_gain=0,
        geometry_queries=0,reused_observations=0,search_clock_started=False,search_clock_start_wall_s=0.,search_wall_s=0.,
        total_hard_wall_s=perf_counter()-began,soft_wall_accounting=soft_wall_accounting)
    priority=min(row[:3] for row in ranked)
    tied=[row for row in ranked if row[:3]==priority]
    gaps={}
    if len(tied)>1:
        config=_read(station.root/'station_config.json')
        speeds=np.r_[config['planning_rail_speed_limit_m_s'],np.deg2rad(config['planning_joint_speed_limits_deg_s'])]
        for _,_,_,key,candidate,_,network in tied:
            gaps[key]=network.initial_gap_s(candidate['robot_id'],candidate['process']['q7'],speeds)
    selected=min(tied,key=lambda row:(gaps.get(row[3],0.),row[3]))
    initial_choice=selected[4]['mode_id']
    selected=prefer_finishing_mode(ranked,selected,old.get('near_end_mode'))
    service_min,service_mean,_,component_id,mode,component,graph=selected
    rid,tool=mode['robot_id'],mode['tool_symbol']
    context=digest(dict(profile=profile['profile_id'],physical=station.paper_physical_components,
                        frames={r:p['world_from_base_zero_m']for r,p in profile['robots'].items()}))
    output=Path(folder)/'air_feedback'/uuid4().hex
    phase_wall_s['graph_prepare_s']=perf_counter()-phase_began;phase_began=perf_counter()
    callbacks=connection_callbacks(station,geometry,rid,tool,output,context,
        maximum_queries=maximum_queries,wall_s=wall_s,current_along_qualified=mode['mode_id']in current_along_mode_ids,verified_modes=modes,
        retained_edges=graph.edges,physical_tool_symbols=[t for t,g in tool_groups[rid].items()if g==tool_groups[rid][tool]],progress=progress,budget_started=began,
        regeneration_query_limit=regeneration_query_limit,regeneration_wall_s=regeneration_wall_s,
        protect_missing_along_reserve=protect_missing_along_reserve,
        needs_generation=lambda w:counterexample_identity(mode['mode_id'],w)not in result.get('entry_follow_counterexample_responses',{}))
    phase_wall_s['callback_cache_prepare_s']=perf_counter()-phase_began;phase_began=perf_counter()
    request=dict(bridge_id='desktop:'+uuid4().hex,robot_id=rid,tool_symbol=tool,source_task_id='@initial',
        target_task_id=mode['task_id'],source_q7=profile['robots'][rid]['initial_q7'],target_q7=mode['process']['q7'][0],
        source_tool_symbol=tool,target_tool_symbol=tool,profile_id=profile['profile_id'],physical_scene=context,
        frontier_service_policy_id=FRONTIER_SERVICE_POLICY,collision_feedback_policy_id=COLLISION_FEEDBACK_POLICY)
    checkpoint_key=digest(dict(mode_id=mode['mode_id'],physical_scene=context,profile_id=profile['profile_id'],
        robot_id=rid,tool_symbol=tool,source_q7=request['source_q7'],target_q7=request['target_q7'],
        axis_limits=callbacks.limits.tolist(),axis_speeds=callbacks.speeds.tolist(),axis_resolution=callbacks.resolution.tolist(),
        air_speed_m_s=callbacks.air_speed_m_s,
        required_separation_m=.001+geometry.geometry_module.NUMERICAL_GUARD_M+1e-7,
        target_seed_policy_id=TARGET_SEED_POLICY,frontier_service_policy_id=FRONTIER_SERVICE_POLICY,
        collision_feedback_policy_id=COLLISION_FEEDBACK_POLICY))
    checkpoint_file=callbacks.point_file.parent/'reverse_states'/(checkpoint_key+'.jsonl.gz')
    resume_checkpoint=load_checkpoint(checkpoint_file)if checkpoint_file.exists()else None
    cursors=dict(old.get('air_bridge_cursors',{}))
    resume=cursors.get(checkpoint_key)
    # Give the opening pivot a first cycle to finish its partially checked
    # edges before starting a separate contact bridge on the same component.
    turns=dict(old.get('opening_turns',{}))
    turn=turns.pop(checkpoint_key,None)
    from aperture_pivot import opening_visit,next_opening_visit
    bridge_points=[] if opening_visit(service_min,turn,resume) else None
    if resume_checkpoint is None:
        frontiers,selection=retained_initial_frontiers(station,graph,request,callbacks,modes,published_paths,old,component_id,bridge_points=bridge_points)
    else:
        existing=resume_checkpoint['kernel_request']['initial_frontier_targets']
        if resume_checkpoint.get('pending_initial_frontiers')or len(existing)>=16:
            frontiers=[]
            if bridge_points is not None:
                retained_initial_frontiers(station,graph,request,callbacks,modes,published_paths,old,component_id,
                    maximum_frontiers=0,bridge_points=bridge_points)
            selection=dict(resuming_original_frontiers=True,retained_frontier_count=len(existing),
                selected_frontier_count=0,pending_frontier_count=len(resume_checkpoint.get('pending_initial_frontiers',[])))
        else:
            frontiers,selection=retained_initial_frontiers(station,graph,request,callbacks,modes,published_paths,old,component_id,
                maximum_frontiers=16,existing_frontiers=existing,bridge_points=bridge_points)
            selection.update(resuming_original_frontiers=True,activation='append at scheduling boundary; suspended actions preserve original frontier indices')
        selection['checkpoint_file']=str(checkpoint_file)
    selection['target_seed_policy_id']=TARGET_SEED_POLICY
    selection['frontier_service_policy_id']=FRONTIER_SERVICE_POLICY
    selection['collision_feedback_policy_id']=COLLISION_FEEDBACK_POLICY
    _save(output/'frontier_selection.json',selection)
    _save(output/'request.json',dict(request,frontier_records=frontiers,maximum_queries=maximum_queries,
        wall_s=wall_s,regeneration_query_limit=regeneration_query_limit,regeneration_wall_s=regeneration_wall_s,
        protect_missing_along_reserve=protect_missing_along_reserve,
        actual_tool_group=tool_groups[rid][tool],target_seed_policy_id=TARGET_SEED_POLICY,
        resume_checkpoint_file=str(checkpoint_file),resuming=resume_checkpoint is not None))
    def record(row):
        with(output/'events.jsonl').open('a',encoding='utf-8')as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
        if row.get('stage')=='reverse_orthogonal_fallback_decided'and row.get('global_gap_improved')is True:
            callbacks.reservation.update(verified_metric_progress_this_call=True,
                metric_progress_event={k:row[k]for k in('stage','node_id','before','after_original_actions','global_gap_improved')})
    ranker=None
    ranker_file=Path(__file__).resolve().parent/'neural_feedback'/'air_feedback_ranker.npz'
    def rank_actions(kernel_request,source_q7,target_q7,predictions):
        nonlocal ranker
        slots=[i for i,prediction in enumerate(predictions)if prediction['eligible']]
        if not slots:return list(predictions),None
        if ranker is None:
            from feedback_ranker import FeedbackRanker
            ranker=FeedbackRanker.for_station(ranker_file,profile,rid)
        return ranker.rank_actions(kernel_request,source_q7,target_q7,predictions)
    phase_wall_s['checkpoint_frontier_prepare_s']=perf_counter()-phase_began;phase_began=perf_counter()
    pivot=None
    from aperture_pivot import repeated_opening_contacts,verify_pivot
    observed=repeated_opening_contacts(resume_checkpoint,rid,tool,context)
    if bridge_points:
        cursors.pop(checkpoint_key,None)
        pivot=recover_air_connection(geometry.arm(rid,tool),bridge_points,mode['process']['q7'],callbacks,resume=resume)
        if pivot.get('cursor'):cursors[checkpoint_key]=pivot['cursor']
        pivot['method']='contact_bridge'
        record(dict(stage='contact_bridge',**pivot))
    if observed>=2 and not pivot:
        geometry.ensure_body()
        vertices=list({id(b.vertices):b.vertices for b in geometry.full_geometry.vehicle}.values())
        # Use actual initial-component membership. A route may be connected
        # through other transfers even if it lacks an individual approach.
        anchors=[(m['mode_id'],q) for m in modes if m['robot_id']==rid
                 and tool_groups[rid].get(m['tool_symbol'])==tool_groups[rid][tool]
                 for q in (m['process']['q7'][0],m['process']['q7'][-1])
                 if graph.component(rid,q)['contains_initial']]
        exits=connected_withdrawals(old.get('withdrawal_points',()),rid,tool,tool_groups,graph)
        pivot=verify_pivot(geometry.arm(rid,tool),request['target_q7'],request['source_q7'],vertices,callbacks,
                           body=geometry.full_geometry,anchors=anchors,exits=exits,turn_bands=geometry.turn_bands)
        record(dict(stage='aperture_pivot',prior_opening_contacts=observed,**pivot))
    if pivot and pivot['status'] in ('pending','checked'):
        driver=dict(method='aperture_pivot',expansions=[],new_direct_failures=[],resume_checkpoint=resume_checkpoint,
            learned_controller_called=False,neural_action_ranking=dict(batch_count=0,inference_calls=0,model_sha256s=[]))
    else:
        driver=plan_component_connection(graph.edges,request,frontier_records=frontiers,
            axis_limits=callbacks.limits,axis_speeds=callbacks.speeds,axis_resolution=callbacks.resolution,
            physical_tool_symbols=[t for t,g in tool_groups[rid].items()if g==tool_groups[rid][tool]],
            observe=callbacks.observe,edge_check=callbacks.edge_check,part_transforms_at=callbacks.part_transforms_at,
            tcp_at=callbacks.tcp_at,contact_models=callbacks.contact_models,budget=callbacks.budget,
            air_speed_m_s=callbacks.air_speed_m_s,
            proposal_required_separation_m=.001+geometry.geometry_module.NUMERICAL_GUARD_M+1e-7,
            retained_contact_models=callbacks.retained_contact_models,on_record=record,resume_checkpoint=resume_checkpoint,
            action_ranker=rank_actions)
    if pivot:
        driver['pivot']=pivot
    search_started=callbacks.reservation['search_started_after_wall_s']
    if search_started is not None:
        callbacks.reservation['search_wall_s']=perf_counter()-callbacks.started-search_started
    phase_wall_s['component_driver_s']=perf_counter()-phase_began;phase_began=perf_counter()
    save_search_result(output,checkpoint_file,driver)
    phase_wall_s['checkpoint_search_write_s']=perf_counter()-phase_began;phase_began=perf_counter()
    air_map={p['air_path_id']:p for p in old.get('paths',[])};added=0
    for path in callbacks.retained:
        if path['q7'][0]==path['q7'][-1]:continue
        aid='feedback:'+digest(dict(robot=rid,tool=tool,q7=path['q7'],time_s=path['time_s']))
        if aid in air_map:continue
        path=dict(path,air_path_id=aid,robot_id=rid,tool_symbol=tool,tool_symbols=[tool]*len(path['q7']),glue_on=[False]*len(path['q7']),
            body_self_verified=True,joint_verified=False,accepted=False,
            static_component=dict(current_required_sampling_complete=True,observation_file=str(callbacks.point_file),
                source_result_file=str(output/'result.json'),body_shifts_m=[0.,-.001,.001],thresholds_m=dict(body=.001,self=.001)),
            source_slices=[dict(connection_request=request['bridge_id'],component_id=component_id)])
        air_map[aid]=path;_,new_edges=build_graph([path])
        for edge in new_edges:graph.add_edge(edge)
        added+=len(new_edges)
    after=covered()
    served=services.setdefault(rid,{}).setdefault(tool_groups[rid][tool],{})
    for task in component['task_ids']:served[task]=served.get(task,0)+1
    failures=dict(old.get('frontier_failure_counts',{}))
    for failure in driver['new_direct_failures']:
        index=int(failure['frontier_id'].rsplit(':',1)[1]);key=driver['initial_frontier_sources'][index]['scoped_frontier_key']
        witness=failure['witness']
        if witness.get('observation_id')is not None and witness.get('valid')is False:failures[key]=failures.get(key,0)+1
    next_turn=next_opening_visit(service_min,turn,pivot)
    if next_turn and not (after-before):
        turns[checkpoint_key]=next_turn
    provider=dict(old,opening_turns=turns,frontier_failure_counts=failures,schema='user_entry_mode_feedback/v1',profile_id=profile['profile_id'],physical_components=station.paper_physical_components,
        base_frames={r:dict(world_from_base_zero_m=p['world_from_base_zero_m'],e1_world_displacement_per_m=p['e1_world_displacement_per_m'])for r,p in profile['robots'].items()},
        source_task_references=old.get('source_task_references',{}),modes=old.get('modes',[]),paths=list(air_map.values()),
        connection_service_counts=services,air_bridge_cursors=cursors,joint_evidence_inherited=False)
    if pivot and pivot.get('status')=='checked' and pivot.get('trials'):
        trial=pivot['trials'][-1]
        if trial.get('gate',{}).get('kind') in ('folded_withdrawal','withdrawal_rejoin'):
            q=trial['q7'][trial['withdrawal_steps']]
            entry=dict(robot_id=rid,tool_symbol=tool,q7=q)
            if graph.component(rid,q)['contains_initial'] and entry not in provider.get('withdrawal_points',()):
                provider['withdrawal_points']=[*provider.get('withdrawal_points',()),entry]
    provider.pop('near_end_mode',None)
    if next_turn in ('near_end','opening_due') and not (after-before):
        provider['near_end_mode']=mode['mode_id']
    provider.pop('connection_attempt_counts',None)
    _save(provider_path(station),provider);callbacks.persist()
    counterexamples=[];seen_witnesses=set()
    for w in connection_witnesses(driver):
        key=w.get('observation_file'),w.get('observation_id')
        if (w.get('valid')is False and w.get('observation_id')is not None and w.get('pair')
            and w.get('physical_scene')==context and key not in seen_witnesses):
            seen_witnesses.add(key);counterexamples.append({k:w[k]for k in
                ('observation_file','observation_id','robot_id','tool_symbol','q7','pair','valid','physical_scene')})
    phase_wall_s['retained_evidence_write_s']=perf_counter()-phase_began
    total_hard_wall_s=perf_counter()-callbacks.started
    receipt=dict(status='connected'if after-before else'pending',target_task_id=mode['task_id'],target_component_task_ids=sorted(component['task_ids']),
        robot_id=rid,tool_symbol=tool,
        component_service_min_before=service_min,component_service_mean_before=service_mean,
        near_end_priority_used=initial_choice!=mode['mode_id'],initial_choice_mode_id=initial_choice,
        component_service_scope='robot_physical_tool_group_task',
        tied_component_count=len(tied),sampled_axis_gap_s=gaps.get(component_id),candidate_gaps_s=gaps,
        source_mode_id=mode['mode_id'],actual_counterexamples=counterexamples,
        regeneration_reservation=dict(callbacks.reservation),regeneration_handoff_due=callbacks.reservation['regeneration_handoff_due'],
        counterexamples_do_not_invalidate_whole_process_or_task=True,
        graph_added_edge_count=added,initial_connected_task_gain=len(after-before),newly_connected_task_ids=sorted(after-before),
        geometry_queries=callbacks.new_queries(),query_counts=callbacks.counts,maximum_total_new_queries=maximum_queries,
        reused_observations=callbacks.counts['reused_states'],
        static_endpoint_references=callbacks.static_endpoint_references,
        wall_s=total_hard_wall_s,total_hard_wall_s=total_hard_wall_s,phase_wall_s=phase_wall_s,
        search_clock_started=search_started is not None,search_clock_start_wall_s=0. if search_started is None else search_started,
        search_wall_s=callbacks.reservation['search_wall_s'],soft_wall_accounting=soft_wall_accounting,
        driver_called=True,provider_path=str(provider_path(station)),output_directory=str(output),
        initial_frontier_count=driver.get('initial_frontier_count'),target_seed_count=driver.get('target_seed_count'),
        checkpoint_file=str(checkpoint_file),resumed_checkpoint=resume_checkpoint is not None,
        learned_controller_called=driver['learned_controller_called'],
        neural_action_ranking=dict(driver['neural_action_ranking'],configured_checkpoint_file=str(ranker_file)),
        joint_verified=False,accepted=False,original_process_curve_changed=False)
    if pivot:
        receipt['aperture_pivot']=dict(method=pivot.get('method','aperture_pivot'),status=pivot['status'],trials=len(pivot['trials']),
            complete_edges=[r['checked_edges'] for r in pivot['trials']])
        if pivot['trials'] and pivot['status']=='pending' and pivot.get('method')!='contact_bridge':
            nodes=pivot['trials'][-1]['q7']
            receipt['aperture_pivot'].update(path_edges=len(nodes)-1,path_digest=digest(nodes))
        if pivot['status']=='exhausted':
            # Exclude timestamps and observation ids. Repeating a checked
            # segment on another failed proposal adds no geometric evidence.
            prefixes={digest(row['q7'][:row['checked_edges']+1]) for row in pivot['trials']
                      if row['checked_edges']}
            receipt['aperture_pivot']['checked_prefix_digest']=digest([mode['mode_id'],sorted(prefixes)])
    if ranker is not None and ranker.disabled_reason:
        receipt['neural_action_ranking']['disabled_reason']=ranker.disabled_reason
    _save(output/'result.json',receipt);return receipt
