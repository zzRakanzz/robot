"""Continue one saved allocation with the same research coordination functions.

This adapter supplies the Station's actual CAD to the research algorithms.
Explicit continuation may generate pending modes and verified short corridors,
then reassign before checking this assignment's common clock.
"""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import ceil
from pathlib import Path
from source_contract import input_backend
from glueplan.air_graph import advancing_pivot
from time import perf_counter
from types import SimpleNamespace
import json,re

from shared_route_common_time import fingerprint,motion_path_id,expected_pair_checks
from paper_closed_loop_shared import ID,PRIORITY_ID,PLANNERS,constraint_binding,require,_pool
from static_body_self_equivalence import static_edge


def read(path):return json.loads(Path(path).read_text('utf-8'))
def save(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
    temporary.replace(path)


def tool_group(station,tool):
    return station.tool_variants[tool].get('zero_tool_to_robot_matrix','default_mount')


def edge_key(robot,tool_group,qa,qb,duration):
    # Absolute cumulative clocks can introduce ~1e-14 s subtraction changes.
    # Same endpoints and same required subdivisions imply the same physical
    # sample positions; a genuinely denser requirement obtains another key.
    divisions=max(1,ceil(duration/.025),ceil(abs(qb[0]-qa[0])/.004),
        *(ceil(abs(a-b)/.01)for a,b in zip(qa[1:],qb[1:])))
    return fingerprint(dict(robot_id=robot,physical_tool_mount=tool_group,q7=[qa,qb],required_subdivisions=divisions))


def execution_components(result,master,modes,paths):
    selected={m['mode_id']:m for m in modes};by_path={p['proposal_id']:p for p in paths}
    chains={r:[] for r in master['robot_chains']};missing=[];exits=[]
    for robot,chain in master['robot_chains'].items():
        for order,row in enumerate(chain,1):
            mode=selected[row['mode_id']];path=by_path.get(row['transfer'].get('path_id'))
            bridge='current:'+robot+':'+row['task_id']
            if path is None:missing.append(dict(robot_id=robot,task_id=row['task_id'],kind='incoming',bridge_id=bridge))
            chains[robot].append(dict(task_id=row['task_id'],robot_id=robot,mode_id=mode['mode_id'],order=order,
                tool_symbol=mode['tool_symbol'],process=mode['process'],static_component=mode['static_component'],
                incoming_air_path=path,incoming_bridge_id=None if path else bridge))
    for row in master['pending_final_exits']:
        path=by_path.get(row.get('path_id'));robot=row['robot_id'];bridge='current:'+robot+':exit'
        if path is None:missing.append(dict(robot_id=robot,task_id=row['task_id'],kind='exit',bridge_id=bridge))
        exits.append(dict(robot_id=robot,task_id=row['task_id'],path=path,bridge_id=None if path else bridge))
    return dict(schema='current_execution_components/v1',run_id=result['run_id'],assignment_id=result['assignment_id'],
        profile_id=result['planning_profile_id'],scenario_id=result['scenario_id'],robot_chains=chains,
        final_exits=exits,missing_connections=missing)


class StationGeometrySource:
    """Use the Station CAD and arm definition without old park-route admission."""
    def __init__(self,station,progress):
        import geometry
        from cooperative_geometry import _load_robot_geometry
        from kinematics import load_arm
        from source_contract import configure_arm
        self.station,self.progress=station,progress;self.geometry_module=geometry
        cached=station.shared_resources.get('paper_pair_geometry')
        if cached is None:
            cached=_load_robot_geometry(station,progress)[0]
            station.shared_resources['paper_pair_geometry']=cached
        self.geometry=cached
        self.base=SimpleNamespace(_load_arm=lambda robot,tool:configure_arm(load_arm(robot,tool),robot))
        self.body=None;self.arm_cache={}
        self.body_model_reused=False;self.body_model_cache_metadata=None

    def arm(self,robot,tool):
        key=robot,tool
        if key not in self.arm_cache:
            self.arm_cache[key]=replace(self.base._load_arm(robot,tool),rail_bounds=self.station.scenario.profile.rail_interval(robot))
        return self.arm_cache[key]

    def ensure_body(self):
        if self.body is not None:return
        from exact_subset_body_adapter import ExpandedSubsetBVHCache,ExpandedSubsetBodySurfaces
        self.progress(dict(stage='static_geometry_load',completed=0,total=1,message='载入真实车身表面，仅补查本次关胶路径缺少的静态采样'))
        full=self.station.ensure_planner().geometry
        # Reuse only bounded exact-triangle models in this serial Station.
        # Every pose still goes through clearance(), including its coverage
        # check and native distance query; this stores no distance answers.
        settings=dict(max_triangles=1500000,max_models=1024,grid_m=.05,resource_profile='balanced_local')
        configured=self.station.shared_resources.get('paper_exact_body_cache_config')
        if configured is not None:
            if (not isinstance(configured,dict)or
                    set(configured)!={'resource_profile','max_triangles','max_models'}):
                raise ValueError('Explicit body cache configuration requires profile, triangle and model limits only')
            settings.update(configured)
        cap_m=.0022;physical=fingerprint(self.station.paper_physical_components)
        binding=(physical,tuple(settings.items()),cap_m,float(self.geometry_module.NUMERICAL_GUARD_M))
        record=self.station.shared_resources.get('paper_exact_body_model')
        reused=(record is not None and record['full_geometry']is full
            and record['geometry_module']is self.geometry_module and record['binding']==binding)
        if reused:
            record['adapter_reuses']+=1
        else:
            cache=ExpandedSubsetBVHCache(self.geometry_module,full,physical,**settings)
            body=ExpandedSubsetBodySurfaces(self.geometry_module,full,cap_m,cache)
            record=dict(full_geometry=full,geometry_module=self.geometry_module,binding=binding,
                body=body,adapter_reuses=0,turn_bands={})
            self.station.shared_resources['paper_exact_body_model']=record
        self.turn_bands=record['turn_bands']
        self.body=record['body'];self.full_geometry=full;self.body_model_reused=reused
        self.body_model_cache_metadata=dict(model_cache_only=True,cached_distance_observations=0,
            reused_for_this_source=reused,adapter_reuses=record['adapter_reuses'],
            resource_profile=settings['resource_profile'],max_triangles=settings['max_triangles'],
            max_models=settings['max_models'],grid_m=settings['grid_m'],cap_m=cap_m)
        self.progress(dict(stage='static_geometry_load',completed=1,total=1,
            message='复用当前车身检查模型，逐姿态距离仍重新计算'if reused else'当前车身检查模型已准备',
            body_model_cache=self.body_model_cache_metadata))

    def check_static(self,robot,tool,q):
        self.ensure_body();arm=self.arm(robot,tool)
        own=self.geometry.self_clearance(self.geometry.pose(arm,q),cap_m=.0012)
        nominal=self.body.clearance(self.full_geometry.pose(arm,q))
        scenarios=[dict(shift_m=0.,lower_bound_m=nominal[0],pair=nominal[1],source='actual_surface_query',status=nominal[2])]
        for shift in (-.001,.001):
            if nominal[2]=='separated' and nominal[0]>=.0022:
                scenarios.append(dict(shift_m=shift,lower_bound_m=nominal[0]-abs(shift),pair=None,
                    source='distance_translation_lower_bound',status='separated'))
            else:
                base=arm.base_zero.copy();base[1,3]-=shift
                answer=self.body.clearance(self.full_geometry.pose(replace(arm,base_zero=base),q))
                scenarios.append(dict(shift_m=shift,lower_bound_m=answer[0],pair=answer[1],source='actual_surface_query',status=answer[2]))
        valid=own.distance_m>=.001 and all(s['status']=='separated' and s['lower_bound_m']>=.001 for s in scenarios)
        return dict(robot_id=robot,tool_symbol=tool,q7=q,valid=valid,self_lower_bound_m=own.distance_m,
            body_scenarios=scenarios,threshold_m=.001,minimum_is_capped_lower_bound=True,
            limiting_self_parts=own.pair,source='current_Station_original_CAD')

    def transforms_at(self,robot,tool,q,pair,*,body_shift_m=0.):
        """Original rigid part transforms for a reported limiting pair."""
        import numpy as np
        arm=self.arm(robot,tool)
        if body_shift_m:
            base=arm.base_zero.copy();base[1,3]-=body_shift_m;arm=replace(arm,base_zero=base)
        poses=self.geometry.pose(arm,q)
        transforms={part.name:part.transform for part in poses.parts}
        if any(name not in transforms for name in pair):
            self.ensure_body()
            body_names={part.name for part in self.full_geometry.vehicle}
            for name in pair:
                if name not in transforms:
                    if name not in body_names:raise ValueError('Reported part is absent from current source geometry: '+str(name))
                    transforms[name]=np.eye(4)
        return {name:transforms[name] for name in pair}

    def pair_surface_observation(self,robot,tool,q,pair,*,body_shift_m=0.,
            contacts=False,budget_available,on_query):
        """Diagnose one actual pair on this Station's already loaded surfaces.

        Raw FCL distance/nearest points are proposal data, never whole-state
        acceptance. Every distance/contact call consumes the caller budget.
        """
        import numpy as np
        result=dict(robot_id=robot,tool_symbol=tool,q7=list(map(float,q)),pair=list(pair),
            body_shift_m=float(body_shift_m),physical_components=fingerprint(self.station.paper_physical_components),
            status='budget_pending',contacts=[],actual_query_kinds=[],whole_state_accepted=False)
        if not budget_available():return result
        self.ensure_body();arm=self.arm(robot,tool)
        if body_shift_m:
            base=arm.base_zero.copy();base[1,3]-=body_shift_m;arm=replace(arm,base_zero=base)
        pose=self.full_geometry.pose(arm,q);parts={part.name:part for part in pose.parts}
        first=parts[pair[0]];second=parts.get(pair[1])
        obj_b=second.surface_obj()if second is not None else next(
            part.obj for part in self.full_geometry.vehicle if part.name==pair[1])
        fcl=self.geometry_module.fcl;nearest=fcl.DistanceResult()
        if not budget_available():return result
        on_query('pair_distance');result['actual_query_kinds'].append('pair_distance')
        distance=float(fcl.distance(first.surface_obj(),obj_b,
            fcl.DistanceRequest(enable_nearest_points=True,enable_signed_distance=False),nearest))
        result.update(distance_m=distance,nearest_points=np.asarray(nearest.nearest_points,float).tolist(),
            first_transform=first.transform.tolist(),
            second_transform=second.transform.tolist()if second is not None else None,
            numerical_guard_m=float(self.geometry_module.NUMERICAL_GUARD_M),
            distance_is_raw_not_guarded_or_capped=True)
        if contacts and distance<=0.:
            if not budget_available():return result
            on_query('pair_contact');result['actual_query_kinds'].append('pair_contact')
            collision=fcl.CollisionResult()
            fcl.collide(first.surface_obj(),obj_b,
                fcl.CollisionRequest(num_max_contacts=8,enable_contact=True),collision)
            for contact in collision.contacts:
                result['contacts'].append(dict(position=np.asarray(contact.pos,float).tolist(),
                    normal=np.asarray(contact.normal,float).tolist(),
                    penetration_depth_m=float(contact.penetration_depth)))
        result['status']='complete'
        return result


def retained_pose_samples(provider, paths, mount_for):
    """Index valid self/body samples from the exact selected air sources only."""
    from math import isfinite
    def safe(d):
        return type(d) in (float,int) and isfinite(d) and d>=.001
    wanted={s.get('path_id') for p in paths for s in p.get('source_slices',())
            if s.get('kind')=='retained_air_corridor'}
    if not wanted or not provider:return {}
    physical=provider['physical_components'];frames=provider['base_frames']
    def context(data):
        return sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    cold=context(dict(physical=physical,frames=frames))
    feedback=context(dict(physical=physical,profile=provider['profile_id'],
                   frames={r:p['world_from_base_zero_m'] for r,p in frames.items()}))
    files={}
    for entry in provider.get('paths',()):
        if entry['air_path_id'] not in wanted or entry.get('body_self_verified') is not True:continue
        proof=entry['static_component']
        if (proof.get('current_required_sampling_complete') is not True or
            proof.get('body_shifts_m')!=[0.,-.001,.001] or
            proof.get('thresholds_m')!=dict(body=.001,self=.001)):continue
        file=proof.get('observation_file')
        if file:files.setdefault(file,set()).add((entry['robot_id'],entry['tool_symbol']))
    samples={};rejected=set()
    for file in sorted(files):
        path=Path(file)
        if not path.is_file():continue
        with path.open(encoding='utf8') as stream:
            for line in stream:
                try:row=json.loads(line)
                except ValueError:continue
                r=row.get('robot_id');tool=row.get('tool_symbol')
                if ((r,tool) not in files[file] or row.get('physical_scene') not in (cold,feedback)
                        or not row.get('q7') or 'observation_id' not in row):continue
                key=r,mount_for(tool),tuple(row['q7'])
                if row.get('valid') is not True:
                    rejected.add(key);samples.pop(key,None);continue
                scenarios=row.get('body_scenarios',())
                if key in rejected or len(scenarios)!=3 or {s.get('shift_m') for s in scenarios}!={-.001,0.,.001}:continue
                if not (safe(row.get('self_lower_bound_m',row.get('self_clearance_m'))) and
                        all(s.get('status')=='separated' and
                            safe(s.get('lower_bound_m',s.get('clearance_m'))) for s in scenarios)):continue
                samples[key]=(file,row['observation_id'])
    return samples


def retained_sample(samples, robot, mount, a, b, i, n):
    """Match the same rational subdivision in either direction, with no rounding."""
    for x,y,j in ((a,b,i),(b,a,n-i)):
        q=x if j==0 else y if j==n else [u+(v-u)*(j/n) for u,v in zip(x,y)]
        hit=samples.get((robot,mount,tuple(q)))
        if hit:return hit
    return None


def check_selected_static(station,components,source,folder,progress,*,verified_modes=()):
    cache_path=(input_backend()/'paper_algorithm_inputs')/'static_motion_evidence.json'
    cache=read(cache_path)if cache_path.exists()else{}
    frames={r:dict(world_from_base_zero_m=v['world_from_base_zero_m'],e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
        for r,v in station.scenario.profile.to_dict()['robots'].items()}
    edges=cache.get('edges',{})if cache.get('physical_components')==station.paper_physical_components and cache.get('base_frames')==frames else{}
    local_edges=read(folder/'static_edges.json')if(folder/'static_edges.json').exists()else{}
    from paper_cold_modes import shared_static_edges
    edges={**shared_static_edges(station),**edges,**local_edges};observed={};records=[];fresh=0;reused=0
    # Switching the simulated gun off does not change the rigid tool. An
    # unchanged process edge already checked at this sampling density can
    # therefore be traversed as an air move without another CAD query.
    # The caller supplies modes from the current scene-bound pool.
    process_edge_count=0
    for mode in verified_modes:
        proof=mode['static_component']
        if not(proof.get('time_invariant_body_self_available')is True and
            (proof.get('original_25ms_spatial_resolution_sufficient')or
             proof.get('current_required_sampling_complete'))):continue
        path=mode['process'];qs,ts=path['q7'],path['time_s']
        tools=path.get('tool_symbols')or[mode['tool_symbol']]*len(qs)
        process_id=motion_path_id(mode['robot_id'],dict(path,tool_symbol=mode['tool_symbol']))
        for index,(qa,qb,ta,tb)in enumerate(zip(qs,qs[1:],ts,ts[1:])):
            key=edge_key(mode['robot_id'],tool_group(station,tools[index]),qa,qb,tb-ta)
            if key in edges:continue
            edges[key]=dict(status='passed',source='current_mode_identical_process_edge',
                mode_id=mode['mode_id'],original_edge_index=index,
                process_motion_path_id=process_id,
                proof=proof,sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004))
            process_edge_count+=1
    obs_path=folder/'static_observations.jsonl'
    retained=None;replayed=0
    def pose_key(robot,tool,q):return fingerprint([robot,tool_group(station,tool),q])
    if obs_path.exists():
        for line in obs_path.read_text('utf-8').splitlines():
            try:r=json.loads(line)
            except ValueError:continue # Interrupted final write has no geometry result.
            observed[pose_key(r['robot_id'],r['tool_symbol'],r['q7'])]=r
    last_progress=perf_counter()
    def verify_path(robot,path,kind,task,mode_evidence=None):
        nonlocal fresh,reused,last_progress,retained,replayed
        path_id=motion_path_id(robot,path)
        if mode_evidence and mode_evidence.get('time_invariant_body_self_available')is True and (
            mode_evidence.get('original_25ms_spatial_resolution_sufficient')or mode_evidence.get('current_required_sampling_complete')):
            records.append(dict(kind=kind,task_id=task,robot_id=robot,motion_path_id=path_id,status='passed',source=mode_evidence));return
        qs,ts=path['q7'],path['time_s'];tools=path.get('tool_symbols')or[path['tool_symbol']]*len(qs)
        failed=None;references=[]
        segments=list(zip(qs,qs[1:],ts,ts[1:]))or[(qs[0],qs[0],0.,0.)]
        for index,(qa,qb,ta,tb)in enumerate(segments):
            tool=tools[index];duration=tb-ta;group=tool_group(station,tool)
            require(duration>=0 and (duration>0 or qa==qb),'关胶路径包含非正时间运动')
            key=edge_key(robot,group,qa,qb,duration)
            inverse=edge_key(robot,group,qb,qa,duration)
            old=(edges.get(key)or edges.get(inverse)or
                static_edge(station,cache_path,cache,robot,key)or static_edge(station,cache_path,cache,robot,inverse))
            if old and old.get('status')=='passed':reused+=1;references.append(dict(edge_id=key,receipt=old));continue
            count=max(1,ceil(duration/.025),ceil(abs(qb[0]-qa[0])/.004),*(ceil(abs(a-b)/.01)for a,b in zip(qa[1:],qb[1:])))
            from sdk_air_shortcut import verification_sample_indices
            saved={}
            gun=path.get('glue_on')
            off=gun is False or (isinstance(gun,list) and len(gun)==len(qs) and all(x is False for x in gun))
            allow=kind!='process' and off and any(s.get('kind')=='retained_air_corridor'
                for s in path.get('source_slices',()))
            if allow and retained is None:
                from paper_cold_modes import user_provider
                air=[op['incoming_air_path'] for chain in components['robot_chains'].values() for op in chain]
                air.extend(item['path'] for item in components['final_exits'])
                retained=retained_pose_samples(user_provider(station),air,lambda t:fingerprint(tool_group(station,t)))
            for i in verification_sample_indices(count):
                q=qa if i==0 else qb if i==count else[a+(b-a)*i/count for a,b in zip(qa,qb)]
                active_tool=tools[min(index+1,len(tools)-1)]if i==count else tool
                signature=pose_key(robot,active_tool,q);answer=observed.get(signature)
                if answer is None and allow and retained:
                    prior=retained_sample(retained,robot,fingerprint(tool_group(station,active_tool)),qa,qb,i,count)
                    if prior:
                        file,number=prior
                        saved.setdefault(file,[]).append((i,number))
                        replayed+=1;reused+=1
                        continue
                if answer is None:
                    answer=source.check_static(robot,active_tool,q);observed[signature]=answer;fresh+=1
                    with obs_path.open('a',encoding='utf-8')as stream:stream.write(json.dumps(answer,ensure_ascii=False,separators=(',',':'))+'\n')
                else:reused+=1
                if not answer['valid']:failed=answer;break
                if perf_counter()-last_progress>=5.:
                    progress(dict(stage='static_check',completed=index,total=len(segments),message=f'{robot} {task} 静态缺采样复核：新查询 {fresh}，已复用 {reused}'))
                    last_progress=perf_counter()
            if failed:break
            receipt=dict(status='passed',source='current_allocation_actual_static_queries',observation_file=str(obs_path),sampling=dict(dt_s=.025,joint_rad=.01,rail_m=.004))
            if saved:
                receipt.update(source='selected_static_subdivision_evidence',subdivisions=count,
                    retained_observations=saved,joint_verified=False)
                if sum(map(len,saved.values()))==count+1:receipt.pop('observation_file')
            local_edges[key]=edges[key]=receipt;references.append(dict(edge_id=key,receipt=receipt))
            if not saved or len(local_edges)%64==0:save(folder/'static_edges.json',local_edges)
        records.append(dict(kind=kind,task_id=task,robot_id=robot,motion_path_id=path_id,status='failed'if failed else'passed',
            failure=failed,edge_references=references))
    for robot,chain in components['robot_chains'].items():
        for op in chain:
            verify_path(robot,dict(op['process'],tool_symbol=op['tool_symbol']),'process',op['task_id'],op['static_component'])
            verify_path(robot,op['incoming_air_path'],'incoming_air',op['task_id'])
    for row in components['final_exits']:verify_path(row['robot_id'],row['path'],'final_exit',row['task_id'])
    receipt=dict(schema='selected_execution_static_receipt/v1',status='complete'if all(r['status']=='passed'for r in records)else'pending',
        execution_component_run_id=components['run_id'],assignment_id=components['assignment_id'],profile_id=components['profile_id'],
        selected_bridge_path_ids=[],components=records,geometry_queries=fresh,reused_component_or_pose_count=reused,
        body_shifts_m=[0.,-.001,.001],thresholds_m=dict(body=.001,self=.001),
        reused_static_subdivision_count=replayed,eligible_retained_process_edge_count=process_edge_count)
    if replayed:save(folder/'static_edges.json',local_edges)
    save(folder/'selected_static_receipt.json',receipt);return receipt


def repair_temporal_assignment(station,request,result,master,modes,temporal,folder,progress,*,optimization_budget):
    from paper_closed_loop_shared import plan as reassign
    from paper_temporal_feedback import repair_choices,successor_rejection
    attempts=list(result.get('temporal_repair_attempts',[]))
    tried={r['choice_id']for r in attempts}
    choices=[c for c in repair_choices(result,master,modes,temporal)if c['choice_id']not in tried]
    for choice in choices[:4]:
        if _optimization_remaining(optimization_budget)<=0.:
            result['temporal_repair_status']='optimization_budget_reached'
            save(folder/'result.json',result);return result
        progress(dict(stage='temporal_feedback_reassignment',completed=0,total=1,
            message=f"将真实机间冲突反馈分配：为{choice['task_id']}尝试{'替代完整模式'if choice['kind']=='alternative_mode'else'另一任务邻接与关胶通路'}"))
        attempt=dict(choice_id=choice['choice_id'],trigger=choice,status='proposed')
        try:
            child=reassign(station,dict(request,action='paper_plan'),progress,temporal_repair=choice,prepare_candidates=False)
        except ValueError as error:
            attempt.update(status='no_eligible_alternative',reason=str(error));attempts.append(attempt);continue
        child_folder=station.results_dir/'paper_closed_loop'/child['run_id']
        reason=successor_rejection(result,child,read(child_folder/'master.json'))
        attempt.update(successor_run_id=child['run_id'],successor_assignment_id=child['assignment_id'])
        if reason:
            attempt.update(status='rejected_before_execution',reason=reason);attempts.append(attempt)
            child.update(status='temporal_reassignment_rejected',repair_rejection=reason,
                predecessor_run_id=result['run_id'])
            save(child_folder/'result.json',child);continue
        attempt['status']='selected_for_actual_reverification';attempts.append(attempt)
        result.update(temporal_repair_attempts=attempts,temporal_repair_successor_run_id=child['run_id'])
        save(folder/'result.json',result)
        child.update(predecessor_run_id=result['run_id'],temporal_repair_attempts=deepcopy(attempts),
            temporal_repair_ancestor_assignment_ids=sorted(set(result.get('temporal_repair_ancestor_assignment_ids',[]))|{result['assignment_id']}),
            identical_geometry_source_run_ids=list(dict.fromkeys([*result.get('identical_geometry_source_run_ids',[]),result['run_id']])))
        save(child_folder/'result.json',child)
        # One changed assignment receives a full common-time search per click.
        # If it still fails, the next explicit continuation can choose another
        # concrete branch; no task is silently removed to manufacture success.
        answer=continue_plan(station,dict(request,action='paper_continue',paper_run_id=child['run_id'],assignment_id=child['assignment_id']),
            progress,generate_pending=False,allow_temporal_reassignment=False,_optimization_budget=optimization_budget)
        result['temporal_repair_successor_status']=dict(run_id=answer['run_id'],assignment_id=answer['assignment_id'],
            status=answer['status'],joint_verified=answer.get('joint_verified',False))
        save(folder/'result.json',result);return answer
    remaining=max(0,len(choices)-4)
    result.update(temporal_repair_attempts=attempts,remaining_feedback_choice_count=remaining,
        temporal_repair_status='untried_feedback_choices_remain'if remaining else'no_complete_alternative_in_current_choices',
        next_required_action='继续尝试已记录的其他冲突修复分支'if remaining else
            '补充冲突任务的完整替代模式或关胶通路；保留当前任务，未证明不可达')
    save(folder/'result.json',result);return result



def challenge_numeric_assignment(station,request,result,master,modes,paths,current_modes,folder,progress,*,
        operation_started,geometry_source,optimization_budget,proposed_result=None,mode_strategy=None):
    """Optimize a shorter allocation through the existing continuation, retaining the feasible parent."""
    from paper_closed_loop_shared import plan as reassign
    from paper_temporal_feedback import successor_rejection
    qualified_parent=all(result.get(k)is True for k in('accepted','joint_verified','replay_ready'))
    if request['planning_algorithm_id']!=ID or not(result.get('verified_incumbent')or qualified_parent):
        return None
    candidate_file=(folder/'numeric_candidate_master.json'if proposed_result is None else
        station.results_dir/'paper_closed_loop'/proposed_result['run_id']/'master.json')
    if not candidate_file.exists():return None
    proposed=read(candidate_file)
    proposed_tasks={row['task_id']for chain in proposed['robot_chains'].values()for row in chain}
    if not set(result['covered_task_ids'])<=proposed_tasks:return None
    if(any(not row['transfer']['path_available']for chain in proposed['robot_chains'].values()for row in chain)
        or any('path_id'not in row for row in proposed['pending_final_exits'])):
        return None
    bound=result.get('makespan_s',result['selected_feasible_Cmax_s'])
    # Equal completion estimates can still improve the shared processing
    # intervals. Keep them for the actual lexicographic joint-time check.
    if len(proposed_tasks)==result['covered_count'] and proposed['estimated_complete_cycle_makespan_s']>bound+1e-9:
        return None
    key=fingerprint(dict(profile=result['planning_profile_id'],constraint=result['constraint'],
        chains={r:[dict(task_id=row['task_id'],mode_id=row['mode_id'],transfer=row['transfer'])for row in chain]
            for r,chain in proposed['robot_chains'].items()},final_exits=proposed['pending_final_exits']))
    previous=result.get('numeric_candidate_feedback',{})
    if previous.get('candidate_key')==key and previous.get('status')in('no_improvement','rejected_before_execution'):
        return None
    if _optimization_remaining(optimization_budget,start=True)<=0.:return None
    parent=result if qualified_parent else _publish_selected_incumbent(station,request,result,master,modes,paths,current_modes,folder,progress,
        operation_started=operation_started,repair_geometry_queries=0,geometry_source=geometry_source,
        pending_search_attempted=False)
    def score(value):
        overlap=value['verified_playback']['motion_overlap']['glue_on']
        return (-value['covered_count'],round(value['makespan_s'],9),
            -round(overlap['all_robot_s'],9),-round(overlap['at_least_two_s'],9))
    def parent_summary(search_status,child=None):
        proved=parent.get('accepted')is True and parent.get('joint_verified')is True
        before=score(parent)if proved else None
        current=parent['makespan_s']if proved else bound
        parent['cycle_optimization']=dict(status='incumbent_retained'if proved else'pending',
            scope='numeric_assignment_challenge',before_Cmax_s=current,after_Cmax_s=current,
            robot_count=len(station.scenario.profile.robot_ids),
            before_all_robot_s=-before[2]if before else None,after_all_robot_s=-before[2]if before else None,
            search_status=search_status,candidate_run_id=child['run_id']if child else None,
            candidate_assignment_id=child['assignment_id']if child else None)
        if len(station.scenario.profile.robot_ids)==4:
            parent['cycle_optimization'].update(before_T4_s=-before[2]if before else None,after_T4_s=-before[2]if before else None)
    if not parent.get('joint_verified'):
        parent_summary(parent['status']);save(folder/'result.json',parent);return parent
    if proposed_result is not None:
        child=proposed_result
        child_folder=station.results_dir/'paper_closed_loop'/child['run_id']
        reason=successor_rejection(parent,child,read(child_folder/'master.json'))
        if reason:return None
        child.update(predecessor_run_id=parent['run_id'],
            identical_geometry_source_run_ids=list(dict.fromkeys([
                *parent.get('identical_geometry_source_run_ids',[]),parent['run_id']])))
        save(child_folder/'result.json',child)
    elif previous.get('candidate_key')==key and previous.get('successor_run_id'):
        child_folder=station.results_dir/'paper_closed_loop'/previous['successor_run_id']
        child=read(child_folder/'result.json')
    else:
        progress(dict(stage='allocation_candidate_challenge',completed=0,total=1,
            message='保留当前完整可行上界，实际核验新任务顺序及其共同时间'))
        child=reassign(station,dict(request,action='paper_plan'),progress,retain_verified_incumbent=False,prepare_candidates=False)
        child_folder=station.results_dir/'paper_closed_loop'/child['run_id']
        reason=successor_rejection(parent,child,read(child_folder/'master.json'))
        if reason:
            parent['numeric_candidate_feedback']=dict(candidate_key=key,status='rejected_before_execution',
                reason=reason,successor_run_id=child['run_id'],successor_assignment_id=child['assignment_id'])
            parent_summary('rejected_before_execution',child);save(folder/'result.json',parent);return parent
        child.update(predecessor_run_id=parent['run_id'],
            temporal_repair_attempts=deepcopy(parent.get('temporal_repair_attempts',[])),
            temporal_repair_ancestor_assignment_ids=sorted(
                set(parent.get('temporal_repair_ancestor_assignment_ids',[]))|{parent['assignment_id']}),
            identical_geometry_source_run_ids=list(dict.fromkeys([
                *parent.get('identical_geometry_source_run_ids',[]),parent['run_id']])))
        save(child_folder/'result.json',child)
    # The number is a pruning target only for this exact coverage set.
    if set(child['covered_task_ids'])==set(parent['covered_task_ids']):
        optimization_budget['makespan_bound']=dict(task_ids=sorted(parent['covered_task_ids']),Cmax_s=parent['makespan_s'])
    else:optimization_budget.pop('makespan_bound',None)
    child_accepted=(child.get('accepted')is True and child.get('joint_verified')is True and child.get('replay_ready')is True)
    child_action='paper_optimize_cycle'if child_accepted else'paper_continue'
    child=continue_plan(station,dict(request,action=child_action,paper_run_id=child['run_id'],
        assignment_id=child['assignment_id']),progress,generate_pending=False,
        allow_temporal_reassignment=True,_optimization_budget=optimization_budget,mode_strategy=mode_strategy)
    # The existing conflict repair may return a successor of the challenged run.
    child_folder=station.results_dir/'paper_closed_loop'/child['run_id']
    native_file=child_folder/'pair_result.json'
    attempt=child.get('cycle_optimization',{}).get('attempt')if child_action=='paper_optimize_cycle'else None
    if attempt:native_file=child_folder/'cycle_optimization'/attempt/'pair_result.json'
    native=read(native_file)if native_file.exists()else{}
    search_state={field:native.get(field)for field in('optimization_budget_exhausted',
        'candidate_budget_exhausted','search_stopped_by_query_budget','local_frontier_remaining','unfinished_candidate')}
    search_pending=(child.get('optimization_budget',{}).get('exhausted',False)
        or any(search_state.get(k)for k in('optimization_budget_exhausted','candidate_budget_exhausted','search_stopped_by_query_budget'))
        or (search_state.get('local_frontier_remaining')or 0)>0 or search_state.get('unfinished_candidate')is not None)
    complete=(child.get('accepted')is True and child.get('joint_verified')is True
        and child.get('replay_ready')is True and set(parent['covered_task_ids'])<=set(child['covered_task_ids']))
    improved=complete and score(child)<score(parent)
    search_status=('improved'if improved else'pending_optimization'if complete and search_pending
        else'no_improvement'if complete else'pending')
    record=dict(candidate_key=key,status=search_status,
        successor_run_id=child['run_id'],successor_assignment_id=child['assignment_id'],
        successor_status=child['status'],successor_joint_verified=child.get('joint_verified',False),
        bound_Cmax_s=parent['makespan_s'],bound_task_ids=sorted(parent['covered_task_ids']),
        candidate_Cmax_s=child.get('makespan_s')if complete else None,
        native_search_state=search_state,native_result_file=str(native_file),
        original_feasible_parent_run_id=parent['run_id'],original_feasible_parent_assignment_id=parent['assignment_id'],
        new_geometry_queries=child['new_geometry_queries'],old_clock_used_for_child_acceptance=False)
    parent['numeric_candidate_feedback']=record
    parent['new_geometry_queries']+=child['new_geometry_queries']
    parent_summary(search_status,child);save(folder/'result.json',parent)
    if not improved:return parent
    child['numeric_candidate_feedback']=record
    before=score(parent);after=score(child)
    child['cycle_optimization']=dict(status='improved',scope='new_task_sequence_actual_joint_verification',
        before_Cmax_s=parent['makespan_s'],after_Cmax_s=child['makespan_s'],
        robot_count=len(station.scenario.profile.robot_ids),
        before_all_robot_s=-before[2],after_all_robot_s=-after[2],search_status=search_status,
        candidate_run_id=child['run_id'],candidate_assignment_id=child['assignment_id'],native_result_file=str(native_file))
    if len(station.scenario.profile.robot_ids)==4:
        child['cycle_optimization'].update(before_T4_s=-before[2],after_T4_s=-after[2])
    save(child_folder/'result.json',child)
    return child

def prioritized_seed(station,components):
    path=(input_backend()/'paper_algorithm_inputs')/'prioritized_timing_seed.json'
    if not path.exists():return None,None
    data=read(path)
    if data['profile_id']!=station.scenario.profile.profile_id or data['physical_components']!=station.paper_physical_components:
        return None,None
    from compose_current_execution import compose_execution
    events=compose_execution(components,[],station.scenario.profile,events_only=True)['original_events']
    actual_nodes={(e['robot_id'],e['air_owner_id'],str(e['air_source_node_index']))for e in events if'air_source_node_index'in e}
    waits={}
    for robot,owners in data.get('air_node_waits_s',{}).items():
        for owner,values in owners.items():
            for index,duration in values.items():
                if(robot,owner,str(index))in actual_nodes:waits.setdefault(robot,{}).setdefault(owner,{})[str(index)]=duration
    seed=dict(profile_id=data['profile_id'],source_run_id=data['source_run_id'],
        start_delays_s=data['start_delays_s'],air_node_waits_s=waits)
    order=data.get('priority_order')
    if not isinstance(order,list)or sorted(order)!=sorted(components['robot_chains']):order=None
    return seed,order


def neural_action_ranking_summary(rows):
    summaries=[row.get('neural_action_ranking',{})for row in rows]
    return dict(batch_count=sum(row.get('batch_count',0)for row in summaries),
        inference_calls=sum(row.get('inference_calls',0)for row in summaries),
        model_sha256s=sorted({value for row in summaries for value in row.get('model_sha256s',[])}),
        actual_new_batches_only=True,pending_lists_reordered=False)


def connection_feedback_rounds(station,result,folder,source,progress,*,current_modes,maximum_queries=600,wall_s=120.,ledger=None,phase_query_limit=None,phase_wall_s=None,protect_missing_along_reserve=False):
    """Consume new retained edges under one finite connection-repair budget."""
    from paper_air_feedback import generate_connection_feedback
    qualified_along_mode_ids={m['mode_id']for m in current_modes if m.get('whole_process_reachable')is True
        and(m.get('static_component',{}).get('current_required_sampling_complete')is True
            or m.get('static_component',{}).get('original_25ms_spatial_resolution_sufficient')is True)}
    ledger={}if ledger is None else ledger
    if not ledger:
        ledger.update(began=perf_counter(),maximum_queries=maximum_queries,wall_s=wall_s,
            rounds=[],geometry_queries=0,reused_observations=0,graph_added_edge_count=0,newly_connected_task_ids=[])
    began=ledger['began'];maximum_queries=ledger['maximum_queries'];wall_s=ledger['wall_s']
    rounds=ledger['rounds'];fresh=ledger['geometry_queries'];reused=ledger['reused_observations']
    edge_gain=ledger['graph_added_edge_count'];connected=set(ledger['newly_connected_task_ids'])
    phase_search_used_s=0.;phase_initial_queries=fresh
    while True:
        remaining_queries=maximum_queries-fresh-ledger.get('generation_geometry_queries',0)
        remaining_wall=wall_s-(perf_counter()-began)
        # Zero is an intentional generation-first phase. Positive limits are
        # reservations, released in-place unless a real collision needs generation.
        if phase_query_limit==0 or phase_wall_s==0:break
        reserve_queries=None if phase_query_limit is None else max(0,phase_query_limit-(fresh-phase_initial_queries))
        reserve_wall=None if phase_wall_s is None else max(0.,phase_wall_s-phase_search_used_s)
        if remaining_queries<=0 or remaining_wall<=0:break
        if protect_missing_along_reserve and(reserve_wall==0 or reserve_queries==0):break
        row=generate_connection_feedback(station,result,folder,source,progress,
            current_along_mode_ids=qualified_along_mode_ids,maximum_queries=remaining_queries,wall_s=remaining_wall,
            regeneration_query_limit=reserve_queries,regeneration_wall_s=reserve_wall,
            protect_missing_along_reserve=protect_missing_along_reserve)
        if row.get('driver_called'):phase_search_used_s+=row['regeneration_reservation']['search_wall_s']
        rounds.append(row);fresh+=row['geometry_queries'];reused+=row.get('reused_observations',0)
        edge_gain+=row['graph_added_edge_count'];connected.update(row.get('newly_connected_task_ids',[]))
        ledger.update(geometry_queries=fresh,reused_observations=reused,
            graph_added_edge_count=edge_gain,newly_connected_task_ids=sorted(connected))
        # A complete connection is consumed by reallocation below. A finite
        # branch without new geometry cannot justify another automatic round.
        if row.get('regeneration_handoff_due')or row['initial_connected_task_gain']or row['graph_added_edge_count']<=0:break
    last=rounds[-1]if rounds else dict(status='connection_budget_pending')
    neural=neural_action_ranking_summary(rounds)
    return dict(last,graph_added_edge_count=edge_gain,initial_connected_task_gain=len(connected),
        newly_connected_task_ids=sorted(connected),geometry_queries=fresh,reused_observations=reused,
        wall_s=perf_counter()-began,rounds=rounds,wall_budget_exceeded=perf_counter()-began>wall_s,
        learned_controller_called=neural['inference_calls']>0,neural_action_ranking=neural,
        connection_budget=dict(maximum_queries=maximum_queries,wall_s=wall_s,phase_search_wall_s=phase_search_used_s,
            generation_geometry_queries=ledger.get('generation_geometry_queries',0),
            remaining_queries=max(0,maximum_queries-fresh-ledger.get('generation_geometry_queries',0)),remaining_wall_s=max(0.,wall_s-(perf_counter()-began))))


def counterexample_identity(mode_id,witness):
    return fingerprint(dict(mode_id=mode_id,physical_scene=witness['physical_scene'],
        robot_id=witness['robot_id'],tool_symbol=witness['tool_symbol'],q7=witness['q7'],pair=witness['pair']))


def existing_counterexample_records(feedback,current_modes):
    current={m['mode_id']:m for m in current_modes};records={}
    for row in [*(feedback.get('rounds')or[feedback]),*feedback.get('counterexample_history',[])]:
        mode=current.get(row.get('source_mode_id'))
        if mode is None or row.get('initial_connected_task_gain',0)>0 or mode['task_id']!=row.get('target_task_id'):continue
        for witness in row.get('actual_counterexamples',[]):
            if witness.get('observation_id')is not None and witness.get('valid')is False and witness.get('pair'):
                key=counterexample_identity(mode['mode_id'],witness)
                records[key]=dict(counterexample_id=key,task_id=mode['task_id'],mode_id=mode['mode_id'],witness=witness)
    return records


def generation_counterexample_responses(feedback,current_modes,generated,requested_tasks):
    attempted=set(generated.get('attempted_task_ids',[]))&set(requested_tasks)
    return {key:dict(record,generation_output=generated['raw_output'],
        generation_attempted=True,mode_or_task_rejected=False)
        for key,record in existing_counterexample_records(feedback,current_modes).items()
        if record['task_id']in attempted}


def counterexample_responses(result):
    return dict(result.get('entry_follow_counterexample_responses',{}))


def blocked_existing_tasks(feedback,current_modes,responses=()):
    return {row['task_id']for key,row in existing_counterexample_records(feedback,current_modes).items()if key not in responses}


def resumable_point_tasks(provider,task_ids,current_modes,responses):
    """Read only evidence already retained by the current filtered provider."""
    if not provider:return set(),set()
    from generate_remaining_process_modes import (qualified_current_proposal_keys,completed_point_workflows,
        point_workflow_key,point_partial,complete_hard_entry,entry_binding,entry_next_identity,entry_identity_key)
    wanted=set(task_ids);found=set();open_entries=set();paths={};completed={task:set()for task in wanted};seen_sources=set()
    for mode in current_modes:
        task=mode['task_id']
        if task not in wanted or mode.get('source_provider')!='user_generated':continue
        qualified=qualified_current_proposal_keys(current_modes,task,provider['profile_id'])
        key=(mode['robot_id'],mode['tool_symbol'],tuple(tuple(q)for q in mode['process']['q7']))
        if key not in qualified:continue
        source=mode['static_component']['source_result_file']
        if(task,source)in seen_sources:continue
        seen_sources.add((task,source))
        raw=read(source)
        if raw['profile_id']!=provider['profile_id']:continue
        source_keys={(m['robot_id'],m['tool_symbol'],tuple(tuple(q)for q in m['process']['q7']))
            for m in raw['modes']if m['task_id']==task}
        attempts=[a for r in raw['records']if r['task_id']==task for a in r['attempts']
            if a.get('status')=='body_self_process_passed']
        completed[task].update(completed_point_workflows(attempts,qualified&source_keys))
    physical_scene=fingerprint(dict(physical=provider['physical_components'],frames=provider['base_frames']))
    for seed in provider.get('attempted_entry_seeds',[]):
        task=seed['task_id'];saved=seed.get('last_output')
        if task in wanted and saved:paths.setdefault(task,set()).add(Path(saved))
    # Read only the latest actual task source; older responses confirm provenance, not new work.
    response_paths={task:set()for task in wanted}
    for row in responses.values():
        if row['task_id']in wanted and row['generation_attempted']:
            response_paths[row['task_id']].add(Path(row['generation_output']))
    for task in wanted:
        candidates=paths.get(task,set())|response_paths[task]
        candidates=[p for p in candidates if(p/'process_modes.json').is_file()]
        if candidates:
            latest=max(candidates,key=lambda p:((p/'process_modes.json').stat().st_mtime_ns,str(p)))
            paths.setdefault(task,set()).add(latest)
    for task,outputs in paths.items():
        outputs=sorted((p for p in outputs if(p/'process_modes.json').is_file()),
            key=lambda p:((p/'process_modes.json').stat().st_mtime_ns,str(p)),reverse=True)
        active_source=outputs[0]if outputs else None
        latest_domain=None;domain_locked=False;hard_entries={};closed_steps=set()
        for path in outputs:
          if path!=active_source and task in found:break
          try:
            raw=read(path/'process_modes.json');reference=read(path.parent/'reference_curves.json')
            if raw['profile_id']!=provider['profile_id']:continue
            if reference['current_task_references'].get(task)!=provider['source_task_references'].get(task):continue
            # A completed exact workflow yields to connection repair; a
            # different actual seed or direction field remains independent work.
            file=path/'body_self_complete_observations.jsonl'
            if not file.exists():file=path/'body_self_observations.jsonl'
            observed={(v['robot_id'],v['tool_symbol'],tuple(v['q7'])):v
                for v in map(json.loads,file.read_text('utf-8').splitlines())}
            for record in raw['records']:
                if record['task_id']!=task:continue
                if not domain_locked:
                    latest_domain=record.get('entry_search_domain');domain_locked=True
                for attempt_index,attempt in enumerate(record['attempts']):
                    entry=attempt.get('entry_continuation')or{}
                    hard=entry.get('hard_predecessor_method')=='valid_prefix_hard_step/v1'
                    # Old line prefixes do not reopen the registered stage; actual latest hard work may continue.
                    if hard and path!=active_source:continue
                    if latest_domain=='registered_axes'and attempt.get('entry_search_domain')!='registered_axes'and not hard:continue
                    if point_workflow_key(attempt)in completed[task]:continue
                    partial=(attempt.get('failure')or{}).get('partial_point_follow')or attempt.get('point_proposal')or{}
                    qs=partial.get('q7',[]);us=partial.get('source_u',[])
                    point_prefix=bool(qs)and len(qs)==len(us)and partial.get('entry_source_u')in us
                    if not point_prefix or hard:
                        qs=entry.get('q7',[]);fractions=entry.get('fraction',[])
                        if (entry.get('policy')!='verified_anchor_closed_gun_point_continuation/v1'
                                or entry.get('profile_id')!=provider['profile_id']or entry.get('physical_scene')!=physical_scene
                                or entry.get('robot_id')!=attempt['robot_id']or entry.get('tool_symbol')!=attempt['tool_symbol']
                                or (attempt.get('status')not in(('search_pending','geometry_guided_failure')if hard else('search_pending',))and entry.get('complete')is not True)
                                or not qs or len(qs)!=len(fractions)or fractions[0]!=0.
                                or qs[0]!=entry.get('anchor_q7')or len(entry.get('edges',[]))!=len(qs)-1
                                or not(len(qs)>1 or entry.get('pending_edge')is not None)):continue
                    point_attempt=attempt;source_observed=observed
                    if hard:
                        if (entry['task_id']!=task or entry['reference_revision']!=reference['curves'][task]['reference_revision']
                                or entry['anchor_q7']!=attempt['seed_q7']or any(b<=a for a,b in zip(fractions,fractions[1:]))
                                or not 0.<fractions[-1]<=1. or(entry['complete']and fractions[-1]!=1.)
                                or(not entry['complete']and fractions[-1]>=1.)):continue
                        binding=entry_binding(entry)
                        if entry['complete']and point_workflow_key(attempt)is None:
                            # A current entry-rebind pause owns only a direct reference to its actual along work.
                            failure=attempt.get('failure')or{}
                            if (attempt['status']!='search_pending'or failure.get('entry_phase')is not True
                                    or entry['current_entry_resampling_complete']is not False):continue
                            source=attempt['entry_continuation_source'];donor_path=Path(source['output'])
                            if donor_path==path and source['attempt_index']==attempt_index:continue
                            raw_bytes=(donor_path/'process_modes.json').read_bytes()
                            if sha256(raw_bytes).hexdigest()!=source['process_modes_sha256']:continue
                            donor_raw=json.loads(raw_bytes)
                            donor_reference=read(donor_path.parent/'reference_curves.json')
                            records=[row for row in donor_raw['records']if row['task_id']==task]
                            if (donor_raw['profile_id']!=provider['profile_id']or len(records)!=1
                                    or donor_reference['current_task_references'].get(task)!=provider['source_task_references'].get(task)
                                    or type(source['attempt_index'])is not int
                                    or not 0<=source['attempt_index']<len(records[0]['attempts'])):continue
                            donor=records[0]['attempts'][source['attempt_index']]
                            if (donor['status']!='search_pending'or not complete_hard_entry(donor)
                                    or point_workflow_key(donor)is None
                                    or donor['robot_id']!=attempt['robot_id']or donor['tool_symbol']!=attempt['tool_symbol']
                                    or entry_binding(donor['entry_continuation'])!=binding
                                    or donor['entry_continuation']['q7']!=entry['q7']):continue
                            observation_path=Path(source['observation_file'])
                            if observation_path.parent!=donor_path:continue
                            source_observed={(v['robot_id'],v['tool_symbol'],tuple(v['q7'])):v
                                for v in map(json.loads,observation_path.read_text('utf-8').splitlines())}
                            point_attempt=donor
                    rows=[source_observed.get((attempt['robot_id'],attempt['tool_symbol'],tuple(q)))for q in qs]
                    if not all(row is not None and row['valid']and row['physical_scene']==physical_scene for row in rows):continue
                    if not hard:
                        found.add(task);continue
                    key=entry_identity_key(binding);hard_entries[key]=point_attempt
                    step=entry.get('hard_predecessor_step')
                    if (step is not None and step['identity']['entry_binding']==binding and step['phase']=='done'
                            and(not step['whole_state_accepted']or step.get('dense_status')=='geometry_guided_failure')):
                        closed_steps.add(entry_identity_key(step['identity']))
          except (OSError,ValueError,KeyError,TypeError):continue
        for attempt in hard_entries.values():
            entry=attempt['entry_continuation']
            if attempt['status']!='search_pending':continue
            if entry['complete']:
                qualified=qualified_current_proposal_keys(current_modes,task,provider['profile_id'])
                if (point_workflow_key(attempt)is None
                        or point_workflow_key(attempt)in completed[task]
                        or(attempt['robot_id'],attempt['tool_symbol'],tuple(tuple(q)for q in point_partial(attempt).get('q7',[])))in qualified
                        or(attempt.get('failure')or{}).get('ordinary_finite_episode_already_closed')):continue
            elif entry_identity_key(entry_next_identity(entry))in closed_steps:continue
            open_entries.add(task)
    return found,open_entries


def qualified_connector_work(station,result,current_modes,feedback):
    """Report unfinished connector work without declaring a mode or task failed."""
    from generate_remaining_process_modes import qualified_current_proposal_keys
    profile=station.scenario.profile.to_dict();profile_id=result['planning_profile_id']
    keys={task:qualified_current_proposal_keys(current_modes,task,profile_id)
        for task in {mode['task_id']for mode in current_modes}}
    current={mode['mode_id']:mode for mode in current_modes
        if (mode['robot_id'],mode['tool_symbol'],tuple(tuple(q)for q in mode['process']['q7']))in keys[mode['task_id']]}
    qualified={mode['task_id']for mode in current.values()}
    status={mid:'not_started'for mid in current};checkpoints={}
    context=fingerprint(dict(profile=profile_id,physical=station.paper_physical_components,
        frames={rid:row['world_from_base_zero_m']for rid,row in profile['robots'].items()}))
    rows=[row for source in (result.get('air_connection_feedback',{}),feedback)
        for row in [*(source.get('rounds')or[source]),*source.get('counterexample_history',[])]]
    for row in rows:
        mid=row.get('source_mode_id');mode=current.get(mid);file=row.get('checkpoint_file')
        if mode is None or mode['task_id']!=row.get('target_task_id')or not file:continue
        if file not in checkpoints:
            from paper_air_feedback import read_connector_summary
            path=Path(file)
            checkpoints[file]=read_connector_summary(path) if path.is_file() else None
        checkpoint=checkpoints[file]
        if checkpoint is None:continue
        binding=checkpoint['binding'];rid=mode['robot_id'];tool=mode['tool_symbol']
        if (binding['profile_id']!=profile_id or binding['physical_scene']!=context
                or binding['robot_id']!=rid or binding['tool_symbol']!=tool
                or binding['source_q7']!=profile['robots'][rid]['initial_q7']
                or binding['target_q7']!=mode['process']['q7'][0]):continue
        if checkpoint['pending']:status[mid]='pending'
        elif checkpoint['exhausted'] and status[mid]!='pending':status[mid]='exhausted'
    preferred={mode['task_id']for mid,mode in current.items()if status[mid]!='exhausted'}
    return qualified,preferred,status


def pending_repair_dispatch(station,result,current_modes,provider):
    """Arbitrate unfinished tasks before choosing bridge or entry-follow repair."""
    unresolved=set(result['unresolved_task_ids'])
    along={m['task_id']for m in current_modes}
    counts=result.get('repair_bridge_attempt_counts')
    if counts is None:
        counts={};seen=set();feedback=result.get('air_connection_feedback',{})
        for row in [*(feedback.get('rounds')or[feedback]),*feedback.get('counterexample_history',[])]:
            task=row.get('target_task_id');key=row.get('output_directory')
            if row.get('driver_called')and task and key not in seen:
                seen.add(key);counts[task]=counts.get(task,0)+1
    counts=dict(counts);entries=provider.get('attempt_counts',{})
    candidates=unresolved&along
    scores={t:(max(counts.get(t,0),entries.get(t,0)),entries.get(t,0),counts.get(t,0))for t in candidates}
    minimum=min(scores.values())if scores else None
    priority={t for t,score in scores.items()if score==minimum}
    qualified,pending_connector,connector_status=qualified_connector_work(station,result,current_modes,result.get('air_connection_feedback',{}))
    responses=counterexample_responses(result)
    resumable,open_entries=resumable_point_tasks(provider,candidates,current_modes,responses)
    resumable-=pending_connector
    if resumable:priority=resumable
    # New alternatives need a real unhandled counterexample; started hard-entry work keeps its fair continuation share.
    blocked=(blocked_existing_tasks(result.get('air_connection_feedback',{}),current_modes,responses)|resumable|open_entries)&priority
    bridge=(priority-blocked)|(priority&pending_connector)
    return dict(priority_task_ids=sorted(priority),bridge_task_ids=sorted(bridge),
        resumable_point_task_ids=sorted(resumable),
        open_historical_entry_task_ids=sorted(open_entries&priority),
        qualified_along_task_ids=sorted(qualified),bridge_preferred_connector_task_ids=sorted(pending_connector),
        connector_work_status_by_mode=connector_status,
        entry_follow_task_ids=sorted(blocked),bridge_attempt_counts_before=counts,
        entry_generation_attempt_counts={t:entries.get(t,0)for t in sorted(unresolved)},
        task_priority_scores={t:list(scores[t])for t in sorted(scores)},handled_counterexample_ids=sorted(responses),
        budget_pending_is_not_a_mode_failure=True)


def prepare_before_assignment(station,proposal,progress,*,mode_strategy=None):
    """Prepare missing route choices before committing an execution assignment."""
    from uuid import uuid4
    binding=proposal['constraint']
    identity=dict(profile=proposal['planning_profile_id'],scenario=proposal['scenario_id'],
        physical=station.paper_physical_components,constraint=binding,
        requested_task_ids=proposal['requested_task_ids'],settings=proposal['settings'])
    if mode_strategy is not None:identity['mode_strategy']=mode_strategy.identity
    candidate_id=fingerprint(identity)
    folder=station.results_dir/'paper_candidate_preparation'/candidate_id
    folder.mkdir(parents=True,exist_ok=True)
    state_file=folder/'state.json'
    state=read(state_file)if state_file.exists()else dict(
        schema='reachable_candidate_preparation/v1',candidate_request_id=candidate_id,
        identity=identity,planning_profile_id=proposal['planning_profile_id'],constraint=binding)
    require(state['identity']==identity and state['candidate_request_id']==candidate_id,'候选准备输入已变化')
    state['unresolved_task_ids']=list(proposal['unresolved_task_ids'])
    state['requested_task_ids']=list(proposal['requested_task_ids'])
    # The first cold selection runs before an allocation result exists.
    state['settings']=dict(proposal['settings'])
    state['covered_task_ids']=sorted(set(state['requested_task_ids'])-set(state['unresolved_task_ids']))
    source=StationGeometrySource(station,progress)
    from current_initial_geometry import verify_initial_state
    initial=verify_initial_state(station,source,progress)
    state['current_initial_geometry']=initial
    initial_queries=0 if initial['reused_same_initial_geometry']else initial['static_queries']+initial['pair_queries']
    state['initial_geometry_queries_this_call']=initial_queries
    state['repair_geometry_queries_this_call']=0
    state['candidate_set_changed']=False
    state['neural_action_ranking']=neural_action_ranking_summary([])
    state['learned_controller_called']=False
    state['preparation_attempt_id']=uuid4().hex
    state['new_geometry_queries']=initial_queries
    if initial['passed']:
        before=_pool(station)[0]
        prepared=prepare_pending_routes(station,state,folder,source,progress,current_modes=before,mode_strategy=mode_strategy)
        generated,connections=prepared['generated'],prepared['connections']
        state['neural_action_ranking']=neural_action_ranking_summary([connections])
        state['learned_controller_called']=state['neural_action_ranking']['inference_calls']>0
        state['candidate_set_changed']=bool(generated['generated_mode_count']or generated['connected_mode_count']or connections['initial_connected_task_gain'])
        state['new_geometry_queries']+=prepared['geometry_queries']
        state['status']='route_candidates_updated'if state['candidate_set_changed']else'route_candidates_pending'
    else:
        state['status']='pending_initial_state_repair'
    save(state_file,state)
    return dict(state,candidate_preparation_file=str(state_file),assignment_created=False)


def untried_frontier(points, robots, policy, candidates, served, owners, *, modes=(), arm_for=None,
                     tool_probes=None,spread_probe=False,first_scores=None):
    """Choose one probe across the registered work regions, never assign an owner."""
    import numpy as np
    from cross_side_constraint import evaluate_owner
    from generate_remaining_process_modes import order_parked_targets
    if len(candidates) < 2 or not served:
        return None
    frames = {rid:np.asarray(robot['world_from_base_zero_m'])[:3,3] for rid,robot in robots.items()}
    def region(task):
        xyz = np.asarray(points[task])
        targets = [dict(robot_id=r, e1_bounds_m=robots[r]['fixed_rail_interval_m']) for r in robots
                   if evaluate_owner(points[task],r,frames[r].tolist(),policy)['allowed']]
        if not targets:
            return None
        ordered, scores = order_parked_targets(targets, xyz, robots, policy)
        def cost(row):
            rid = row['robot_id']
            robot = robots[rid]
            axis = np.asarray(robot['e1_world_displacement_per_m'])
            start = frames[rid] + robot['initial_q7'][0] * axis
            s = scores[rid]
            return (round(s['max_axial_overrun_m'],9), s['same_side_as_mean'],
                    float(np.linalg.norm(xyz-start,axis=1).max()), rid)
        return min(map(cost,ordered))
    counts = dict.fromkeys(robots,0)
    tips = {r:[] for r in robots}
    visited={r:[] for r in robots}
    for task in sorted(served & points.keys()):
        rid = owners.get(task)
        if rid not in robots:
            projected = region(task)
            if projected is None:
                continue
            rid = projected[-1]
        else:
            tips[rid].extend([points[task][0],points[task][-1]])
        if spread_probe:visited[rid].append(np.mean(points[task],axis=0))
        counts[rid]+=1
    templates={}
    if modes and arm_for is not None:
        from paper_cold_modes import relative_templates, project_templates
        targets=[dict(robot_id=rid) for rid in robots if not tips[rid]]
        templates=relative_templates(modes,targets,robots,arm_for,policy['center_y_m'])
    tested_by_robot=dict.fromkeys(robots,0)
    for rid in (tool_probes or {}).values():
        if rid in robots:tested_by_robot[rid]+=1
    choices=[]
    for task in sorted(candidates):
        projected = region(task)
        if projected is None:
            continue
        excess,side,distance,rid = projected
        # A previously checked endpoint is a proximity hint, never an inherited connection.
        if tips[rid]:
            endpoints = np.asarray([points[task][0],points[task][-1]])
            distance = float(np.linalg.norm(endpoints[:,None,:]-np.asarray(tips[rid]),axis=2).min())
        residual=None
        if rid in templates:
            hints=project_templates(templates[rid],points[task],task)
            residual=min((h['predicted_error_m'] for h in hints.values()),default=None)
        # A pose-only failure has not tested the swept nozzle on this rail.
        # Allow one new probe until the region acquires its own connected route.
        fresh=(residual is not None and tool_probes is not None and task not in tool_probes)
        if task in served and not fresh:continue
        visits=tested_by_robot[rid] if fresh else counts[rid]
        gap=0.
        if spread_probe and visited[rid]:
            robot=robots[rid]
            axis=np.asarray(robot['e1_world_displacement_per_m'],float)
            lo,hi=robot['fixed_rail_interval_m']
            if hi>lo and axis@axis>0:
                offsets=(np.asarray(visited[rid])-np.mean(points[task],axis=0))@axis
                gap=float(np.min(np.abs(offsets))/((hi-lo)*(axis@axis)))
        choices.append((visits,excess,side,-gap,residual if residual is not None else distance,
                        distance,task,rid,residual))
    if not choices:
        return None
    default=min(choices)
    selected=default
    if first_scores and not spread_probe:
        eligible=[x for x in choices if x[0]<=default[0]+1 and x[-3] in first_scores]
        if eligible:
            selected=min(eligible,key=lambda x:(-first_scores[x[-3]],x))
    *_,negative_gap,_,_,task,rid,residual = selected
    return dict(task=task, estimated_region_robot=rid, previous_probes_by_region=counts,
                first_score=(first_scores or {}).get(task),prior_choice=default[-3],
                axial_probe_gap_fraction=-negative_gap if spread_probe else None,
                first_swept_probe_after_prior_attempt=task in served,
                transfer_residual_m=residual,
                used_endpoint_distance=bool(tips[rid]), assignment_created=False)


def advance_interrupted_follow(provider, missing, checked, results_dir):
    """Advance long prefixes, with bounded retries for contact and exhausted point repair."""
    from generate_remaining_process_modes import interrupted_follow_span
    counts=provider.get('attempt_counts',{})
    # A late best prefix may take one extra turn. A stall invalidates the
    # hint by pass number. A priority turn cannot trigger another in a row.
    advancing=[]
    for task,hint in provider.get('follow_frontier',{}).items():
        count=counts.get(task,0)
        if (task in missing and count>=3 and hint['prior_pass']==count
                and (task,count) not in checked and (task,1-count) not in checked):
            advancing.append(hint)
    if advancing:
        best=min(advancing,key=lambda h:(-h['source_span'],h['prior_pass'],h['task']))
        key=(best['task'],best['prior_pass'])
        checked.add(key)
        # Negative passes distinguish actual priority service from screening.
        checked.add((key[0],-key[1]))
        return dict(best,priority_reason='longer_checked_prefix')
    paths={}
    for row in provider.get('attempted_entry_seeds',()):
        task=row['task_id']
        if task in missing and counts.get(task) in (1,2,3) and row.get('last_output'):
            key=(task,counts[task])
            if key not in checked:paths.setdefault(key,set()).add(Path(row['last_output']))
    root=(Path(results_dir)/'paper_closed_loop').resolve()
    for key,outputs in sorted(paths.items()):
        task,count=key
        checked.add(key)
        paths_here=[p for p in outputs if p.name=='generation' and len(p.parents)>=4
            and p.parents[1].name=='cold_modes' and (p/'process_modes.json').is_file()
            and p.parents[3].samefile(root)]
        if not paths_here:continue
        path=max(paths_here,key=lambda p:(p/'process_modes.json').stat().st_mtime_ns)
        data=read(path/'process_modes.json')
        if data['profile_id']!=provider['profile_id']:continue
        attempts=[a for record in data['records'] if record['task_id']==task for a in record['attempts']]
        best=max(attempts,key=interrupted_follow_span,default=None)
        span=interrupted_follow_span(best)
        if span:
            if count>=2:
                witness=best['failure'].get('observation')or{}
                if not any(s.get('pair')and s['pair'][0].startswith('LINK')
                        and s['clearance_m']<.001 for s in witness.get('body_scenarios',())):continue
                if count==3:
                    previous=best['failure']['partial_point_follow'].get('point_predecessor_qp_action')or{}
                    if previous.get('phase')!='done' or previous.get('whole_state_accepted')is not False:continue
            return dict(task=task,robot_id=best['robot_id'],tool_symbol=best['tool_symbol'],
                        prior_pass=count,source_span=span,point_count=len(best['failure']['partial_point_follow']['q7']))
    return None


def first_outlet_obstruction(provider,missing,modes,screened,results_dir,tool_part):
    """Try a new tool direction, then use its feedback to advance or relax the wrist."""
    from generate_remaining_process_modes import interrupted_follow_span
    if not tool_part:return None
    root=(Path(results_dir)/'paper_closed_loop').resolve()
    served={m['robot_id']for m in modes if m.get('body_self_verified')and m.get('whole_process_reachable')}
    if not served:return None
    outputs={}
    for item in provider.get('attempted_entry_seeds',()):
        task=item['task_id']
        count=provider.get('attempt_counts',{}).get(task)
        if (task not in missing or (task,count) in screened or count not in (1,2,3)
                or not item.get('last_output')):continue
        outputs.setdefault(task,set()).add(Path(item['last_output']))
    best=None
    for task,paths in outputs.items():
        conflicts={}
        count=provider['attempt_counts'][task]
        second=count==2
        wrist=False
        surveyed=False
        blocked_passes={}
        for path in sorted(paths,key=str):
            if (len(path.parents)<4 or path.name!='generation' or path.parents[1].name!='cold_modes'
                    or not (path/'body_self_observations.jsonl').is_file() or not path.parents[3].samefile(root)):continue
            if count>=2:
                receipt=path.parent/'result.json'
                if not receipt.is_file():continue
                trials=[a for a in read(receipt).get('clearance_trials',()) if a['task_id']==task]
                if not trials and not second:continue
                surveyed=surveyed or bool(trials)
                if any(a['valid']for a in trials):
                    data=read(path/'process_modes.json')
                    if data['profile_id']!=provider['profile_id']:continue
                    for record in data['records']:
                        if record['task_id']!=task:continue
                        for attempt in record['attempts']:
                            span=interrupted_follow_span(attempt)
                            if span and (attempt.get('relative_seed')or{}).get('reoriented_after_contact'):
                                return dict(task=task,continue_only=True,source_span=span)
                elif second and not any(a.get('wrist_priority')for a in trials):
                    wrist=wrist or any(a.get('self_pair')or any(s.get('pair')and s['pair'][0]!=tool_part
                        and s['lower_bound_m']<.001 for s in a['body_scenarios'])for a in trials)
                # A wrist adjustment can create its first checked prefix on pass
                # three. Grant one continuation, never a fourth outlet survey.
                if count==3:continue
            blocked={}
            with (path/'body_self_observations.jsonl').open(encoding='utf-8')as stream:
                for line in stream:
                    obs=json.loads(line)
                    rid=obs['robot_id']
                    if rid not in served:continue
                    if any(row.get('pair')and row['pair'][0]==tool_part and row['clearance_m']<.001
                           for row in obs['body_scenarios']):
                        conflicts.setdefault(rid,set()).add(obs['tool_symbol'])
                        blocked.setdefault(rid,set()).add(obs['tool_symbol'])
            for rid,ports in blocked.items():
                if len(ports)>1:blocked_passes[rid]=blocked_passes.get(rid,0)+1
        robots={rid:sorted(tools)for rid,tools in conflicts.items()if len(tools)>1}
        # A second pass may have extended a prefix without ever probing wrist
        # corrections. Require distinct completed passes on the same arm.
        if second and not surveyed and any(n>=2 for n in blocked_passes.values()):
            return dict(task=task,wrist_priority=True,robots=robots,repeated_unsurveyed_contact=True)
        if second and wrist:return dict(task=task,wrist_priority=True,robots=robots)
        if count>=2 or not robots:screened.add((task,count))
        elif best is None or sum(map(len,robots.values()))>best['affected_pairs']:
            best=dict(task=task,robots=robots,affected_pairs=sum(map(len,robots.values())))
    return best


def exhausted_prefixes(result,ready):
    previous=result.get('repair_task_selection') or {}
    records={t:k for t,k in previous.get('exhausted_prefixes',{}).items() if t in ready}
    feedback=result.get('air_connection_feedback') or {}
    pivot=feedback.get('aperture_pivot') or {}
    task=feedback.get('target_task_id')
    if task in ready and task==previous.get('selected_task_id'):
        if pivot.get('status')=='exhausted' and pivot.get('checked_prefix_digest'):
            records[task]=pivot['checked_prefix_digest']
        else:records.pop(task,None)
    return records


def deferred_openings(result, unresolved, along_tasks, last_service):
    """Share attempts with incomplete curves without losing a connector's cursor."""
    ready=unresolved & along_tasks
    missing=unresolved-along_tasks
    if not missing or not ready:return {}
    fresh=sum(not last_service.get(task) for task in missing)
    previous=result.get('repair_task_selection')or{}
    turn=max(last_service.values(),default=0)+1
    history=previous.get('previous_task_last_attempt_sequence',{})
    # Expire first-pass delays as soon as the last untested curve is tried.
    carry=fresh or all(history.get(t) for t in missing)
    wait={task:until for task,until in previous.get('opening_retry_turn',{}).items()
          if carry and task in ready and until>turn}
    feedback=result.get('air_connection_feedback')or{}
    task=feedback.get('target_task_id')
    pivot=feedback.get('aperture_pivot')or{}
    if task in ready and task==previous.get('selected_task_id'):
        wait.pop(task,None)
        signature=pivot.get('checked_prefix_digest')
        repeated=signature and previous.get('exhausted_prefixes',{}).get(task)==signature
        # A bounded search may stop at the very first edge over many turns
        # without ever reporting exhaustion. Preserve its state and return
        # the intervening opportunities to untested curves.
        attempts=result.get('repair_bridge_attempt_counts',{}).get(task,0)
        edges=pivot.get('complete_edges')
        if (pivot.get('status')=='pending' and edges and not any(edges)
                and attempts>=3 and not feedback.get('newly_connected_task_ids')
                and previous.get('attempted_layer')=='entry_exit'):
            from math import ceil,sqrt
            if fresh:
                interval=min(fresh,ceil(sqrt(fresh))*min(4,1+attempts//3))
                wait[task]=turn+interval
            elif pivot.get('method')=='contact_bridge':
                # Reserve at most one layer's share of the plateau budget.
                wait[task]=turn+min(len(missing),ceil(sqrt(len(unresolved))),attempts)
        if (fresh and pivot.get('status')=='exhausted' and pivot.get('trials')
                and (repeated or not any(pivot.get('complete_edges',())))):
            # A first or changed partial connection retains ordinary priority.
            if attempts>=2:wait[task]=turn+min(8,attempts)
    return wait


def next_repair_task(unresolved, along_tasks, last_service, previous_layer, deferred=(), bridge_counts=None):
    """Alternate layers when both have work; within a layer keep oldest first."""
    ready = (unresolved & along_tasks).difference(deferred)
    missing = unresolved - along_tasks
    if ready and missing and bridge_counts:
        # Space repeated connection attempts while fresh curves remain.
        # A progressing pivot is dispatched separately, before this queue.
        from math import ceil, sqrt
        fresh=sum(not last_service.get(t) for t in missing)
        turn=max(last_service.values(),default=0)+1
        ready={t for t in ready if bridge_counts.get(t,0)<2 or
               turn-last_service.get(t,0)>=min(bridge_counts[t],ceil(sqrt(fresh)))}
    if ready and missing:
        pool = missing if previous_layer == 'entry_exit' else ready
    else:
        pool = missing or ready or unresolved
    return min(pool, key=lambda task:(last_service.get(task,0),task))


def outlet_retry_pool(missing,last_service,previous):
    """After an along failure, leave one turn for a fresh curve or another outlet."""
    last=previous.get('selected_task_id')
    if (previous.get('attempted_layer')=='along' and last in missing
            and any(not last_service.get(t) for t in missing if t!=last)):
        return missing-{last}
    return missing


def fresh_curve_turn(missing,last_service,previous):
    """Give a first probe the next along slot after any retry, even across a bridge."""
    if not any(not last_service.get(task) for task in missing):
        return False
    if previous.get('attempted_layer')=='along':
        task=previous.get('selected_task_id')
        return bool(previous.get('previous_task_last_attempt_sequence',{}).get(task))
    return bool(previous.get('first_probe_due'))


def prepare_pending_routes(station,result,folder,source,progress,*,current_modes,mode_strategy=None,fleet_pending=()):
    """One existing bounded repair pass, usable before or after allocation."""
    from paper_cold_modes import generate_missing_modes,user_provider
    source=source or StationGeometrySource(station,progress)
    along_tasks={m['task_id']for m in current_modes}
    all_unresolved=set(result['unresolved_task_ids'])
    priority=all_unresolved.intersection(fleet_pending)
    unresolved=priority or all_unresolved
    # Completion needs both an along route and its initial/exit connections.
    # A newly validated process must not queue behind every untouched task.
    provider=user_provider(station)
    last_service=dict(provider.get('task_last_service_sequence',{}))
    last_service.update(result.get('repair_task_last_attempt_sequence',{}))
    previous_layer=result.get('repair_task_selection',{}).get('attempted_layer')
    continuation=advancing_pivot(result,unresolved,along_tasks)
    deferred=deferred_openings(result,unresolved,along_tasks,last_service)
    selected_task=(continuation['task'] if continuation else
                   next_repair_task(unresolved,along_tasks,last_service,previous_layer,deferred,
                                    result.get('repair_bridge_attempt_counts')))
    frontier=None
    tool_probes=dict(result.get('repair_task_selection',{}).get('swept_probe_regions',{}))
    screened={(task,count) for task,count in result.get('repair_task_selection',{}).get('screened_passes',())
              if task in all_unresolved}
    follow=None
    missing=unresolved-along_tasks
    previous=result.get('repair_task_selection')or{}
    from glueplan.connection_rank import descriptors,observe,rank
    connected=set(result.get("covered_task_ids",()))
    online=result.get("settings",{}).get("online_connection_rank",False)
    samples=observe(previous,connected) if online else []
    first_inputs={}
    first_scores={}
    due=fresh_curve_turn(missing,last_service,previous)
    outlet_pool=outlet_retry_pool(missing,last_service,previous)
    if due:
        outlet_pool={t for t in missing if not last_service.get(t)}
    if selected_task not in along_tasks and not due:
        follow=advance_interrupted_follow(provider,missing,screened,station.results_dir)
        if follow:selected_task=follow['task']
    retry=None
    outlet_screened={(task,count) for task,count in result.get('repair_task_selection',{}).get('outlet_screened_passes',())
                     if task in all_unresolved and provider.get('attempt_counts',{}).get(task)==count}
    if not follow and selected_task not in along_tasks and not due:
        retry=first_outlet_obstruction(provider,outlet_pool,current_modes,outlet_screened,
            station.results_dir,getattr(getattr(source,'geometry_module',None),'TOOL',None))
        if retry:selected_task=retry['task']
    if not follow and not retry and selected_task not in along_tasks and not last_service.get(selected_task):
        served={t for t,n in last_service.items() if n and t in result.get('requested_task_ids',unresolved)}
        candidates={t for t in outlet_pool if not last_service.get(t) and t not in tool_probes}
        if served and len(candidates)>1:
            binding,points,_=constraint_binding(station)
            if not due and len(samples)>=40:
                first_inputs=descriptors(points,connected,sorted(candidates))
                first_scores=rank(samples,first_inputs)
            frontier=untried_frontier(points,station.scenario.profile.to_dict()['robots'],
                binding['policy'],candidates,served,
                {a['seam_id']:a['robot_id']for a in result.get('assignments',[])},
                modes=current_modes,arm_for=source.arm,tool_probes=tool_probes,spread_probe=due,first_scores=first_scores)
            if frontier:
                selected_task=frontier['task']
                if frontier['transfer_residual_m'] is not None:
                    tool_probes[selected_task]=frontier['estimated_region_robot']
    next_service=max(last_service.values(),default=0)+1
    feature=None
    if online and selected_task in missing and not last_service.get(selected_task):
        if selected_task not in first_inputs:
            _,points,_=constraint_binding(station)
            first_inputs=descriptors(points,connected,[selected_task])
        feature=first_inputs[selected_task]
    result['repair_task_selection']=dict(policy='online_connection_rank/v2' if online else 'advance_window_and_long_follow/v10',
        first_attempt_samples=samples,first_attempt_features=feature,
        first_scored_candidates=len(first_scores),
        first_probe_due=due if selected_task in along_tasks else bool(last_service.get(selected_task)),
        reserved_first_probe=due and selected_task not in along_tasks,
        exhausted_prefixes=exhausted_prefixes(result,all_unresolved & along_tasks),
        outlet_retry=retry,outlet_screened_passes=sorted(outlet_screened),
        interrupted_follow=follow,screened_passes=sorted(screened),
        pivot_progress=continuation,opening_retry_turn=deferred,probe_region=frontier,swept_probe_regions=tool_probes,
        previous_layer=previous_layer,connection_queue_count=len(unresolved&along_tasks),
        along_queue_count=len(unresolved-along_tasks),
        unresolved_task_ids=sorted(all_unresolved),selected_task_id=selected_task,
        fleet_priority=bool(priority),
        previous_task_last_attempt_sequence={task:last_service.get(task,0)for task in sorted(all_unresolved)},
        attempted_layer='along'if selected_task not in along_tasks else'entry_exit')
    unresolved={selected_task}
    missing_along=unresolved-along_tasks
    responses=counterexample_responses(result)
    result['entry_follow_counterexample_responses']=responses
    dispatch=pending_repair_dispatch(station,dict(result,unresolved_task_ids=sorted(unresolved)),current_modes,provider)
    priority_tasks=set(dispatch['priority_task_ids'])
    # Retain connector dispatch and checkpoints; defer their service while along routes are missing.
    bridge_tasks=set()if missing_along else set(dispatch['bridge_task_ids'])
    dispatch.update(effective_bridge_task_ids=sorted(bridge_tasks),
        deferred_bridge_task_ids=sorted(set(dispatch['bridge_task_ids'])-bridge_tasks),
        compute_policy='missing_along_first'if missing_along else'original_pending_repair_dispatch')
    previous_blocked=set(dispatch['entry_follow_task_ids'])
    bridge_result=dict(result,unresolved_task_ids=sorted(bridge_tasks))
    progress(dict(stage='repair_task_selection',completed=0,total=len(unresolved),
        message=('先补整段沿胶；已保存的连接进度保留，本轮暂缓前置桥接'if missing_along else
            '在全部未完成任务中安排桥接与替代入口机会'),dispatch=dispatch))
    # Load the one current body model before dividing the finite repair
    # allowance between entry generation and retained-graph connection.
    # This is shared preparation, still charged to the enclosing operation.
    preparation_started=perf_counter()
    source.ensure_body()
    result['repair_geometry_preparation_wall_s']=perf_counter()-preparation_started
    progress(dict(stage='repair_geometry_ready',completed=1,total=1,
        preparation_wall_s=result['repair_geometry_preparation_wall_s'],
        message='本轮车身几何准备完成；在共享预算内选择入口、喷口和关胶连接'))
    connection_ledger={}
    # Missing along routes initialize the same finite ledger without pre-bridge work.
    # When a retained bridge shares the round, cold preparation stays inside its 120-second share.
    connections=connection_feedback_rounds(station,bridge_result,folder,source,progress,current_modes=current_modes,ledger=connection_ledger,
        maximum_queries=1200 if missing_along else 600,
        wall_s=360. if missing_along else 120.,
        phase_query_limit=300 if bridge_tasks and not missing_along else 0,
        phase_wall_s=60. if bridge_tasks and not missing_along else 0.,
        protect_missing_along_reserve=bool(missing_along))
    if not missing_along and bridge_tasks:
        _,pending_connector,connector_status=qualified_connector_work(station,result,current_modes,connections)
    else:
        pending_connector=set(dispatch['bridge_preferred_connector_task_ids'])
        connector_status=dispatch['connector_work_status_by_mode']
    dispatch['bridge_preferred_connector_task_ids_after_prebridge']=sorted(pending_connector)
    dispatch['connector_work_status_after_prebridge']=connector_status
    blocked=set()if missing_along else(previous_blocked|blocked_existing_tasks(connections,current_modes,responses))&priority_tasks
    # A completed component already supplies an entry. Do not spend the
    # remaining budget regenerating the same task from a past failure.
    blocked.difference_update(connections.get('newly_connected_task_ids',[]))
    generation_tasks=sorted(missing_along|blocked)
    qualified_entry_follow=blocked&along_tasks
    # Pass the post-bridge shares already excluded from this cold allowance.
    remaining_wall=connection_ledger['wall_s']-(perf_counter()-connection_ledger['began'])
    remaining_queries=connection_ledger['maximum_queries']-connection_ledger['geometry_queries']
    generation_query_limit=max(0,remaining_queries-(300 if missing_along and bridge_tasks else 0))
    generation_wall_limit=min(120.,remaining_wall)if missing_along and bridge_tasks else remaining_wall
    caller_post_bridge_reservation=(dict(reserved_wall_s=max(0.,remaining_wall-generation_wall_limit),
        reserved_queries=remaining_queries-generation_query_limit)if missing_along and bridge_tasks else None)
    if generation_tasks and remaining_wall>0 and generation_query_limit>0:
        if blocked:progress(dict(stage='blocked_entry_regeneration',completed=0,total=len(blocked),
            message='沿胶路线保留；根据实际连接反例探索未试入口和实体喷口'))
        generated=generate_missing_modes(station,dict(result,unresolved_task_ids=generation_tasks),folder,source,progress,max_tasks=1,
            task_wall_s=generation_wall_limit,
            maximum_queries_per_task=generation_query_limit,entry_follow_task_ids=sorted(blocked),
            caller_post_bridge_reservation=caller_post_bridge_reservation,mode_strategy=mode_strategy)
        connection_ledger['generation_geometry_queries']=generated['geometry_queries']+generated.get('initial_geometry_queries',0)
    else:
        generated=dict(generated_mode_count=0,connected_mode_count=0,
            status='current_mode_generation_budget_pending'if generation_tasks else'existing_process_modes_retained',geometry_queries=0)
    for feedback in(result.get('air_connection_feedback',{}),connections):
        for key,row in generation_counterexample_responses(feedback,current_modes,generated,blocked).items():
            responses.setdefault(key,row)
    result['entry_follow_counterexample_responses']=responses
    no_generation_candidate=(bool(generation_tasks)and not generated.get('attempted_task_ids')
        and not generated['generated_mode_count']and not generated['connected_mode_count'])
    attempted_qualified_entry=bool(set(generated.get('attempted_task_ids',[]))&qualified_entry_follow)
    if generated['generated_mode_count']or no_generation_candidate or(not missing_along and attempted_qualified_entry):
        post_tasks=priority_tasks|set(generated.get('attempted_task_ids',[]))
        connections=connection_feedback_rounds(station,dict(result,unresolved_task_ids=sorted(post_tasks)),
            folder,source,progress,current_modes=_pool(station)[0],ledger=connection_ledger)
    connections['connection_budget'].update(generation_geometry_queries=connection_ledger.get('generation_geometry_queries',0),
        remaining_queries=max(0,connection_ledger['maximum_queries']-connection_ledger['geometry_queries']-connection_ledger.get('generation_geometry_queries',0)),
        remaining_wall_s=max(0.,connection_ledger['wall_s']-(perf_counter()-connection_ledger['began'])))
    connections['wall_s']=perf_counter()-connection_ledger['began']
    connections['wall_budget_exceeded']=connections['wall_s']>connection_ledger['wall_s']
    repair_queries=connection_ledger['geometry_queries']+connection_ledger.get('generation_geometry_queries',0)
    result['repair_geometry_queries_this_call']=repair_queries
    previous_feedback=result.get('air_connection_feedback',{})
    historical=[*(previous_feedback.get('rounds')or[previous_feedback]),*previous_feedback.get('counterexample_history',[])]
    retained={row['source_mode_id']:row for row in historical if row.get('source_mode_id')and row.get('actual_counterexamples')}
    connections['counterexample_history']=list(retained.values())
    result['air_connection_feedback']=connections
    bridge_counts=dict(dispatch['bridge_attempt_counts_before'])
    for row in connection_ledger['rounds']:
        if row.get('driver_called')and row.get('target_task_id'):
            task=row['target_task_id'];bridge_counts[task]=bridge_counts.get(task,0)+1
    result['repair_bridge_attempt_counts']=bridge_counts
    result['repair_task_dispatch']=dispatch
    result['entry_follow_regeneration_task_ids']=sorted(blocked)
    result['cold_mode_feedback']=generated
    result['repair_task_last_attempt_sequence']=dict(last_service,**{selected_task:next_service})
    return dict(geometry_source=source,geometry_queries=repair_queries,
        generated=generated,connections=connections,bridge_counts=bridge_counts,responses=responses)


def continuation_wall_accounting(result,previous_total,operation_wall,entry_run_id,previous_result=None):
    """Charge a whole operation once; its recursive stages are nested costs."""
    previous_result={}if previous_result is None else previous_result
    generated=result.get('cold_mode_feedback',{})
    connected=result.get('air_connection_feedback',{})
    joint_wall=result.get('cooperative_compute_wall_s')
    result.update(last_operation_compute_wall_s=operation_wall,continuation_compute_wall_s=operation_wall,
        total_compute_wall_s=previous_total+operation_wall)
    result['compute_wall_accounting']=dict(schema='whole_continuation_wall_accounting/v1',entry_run_id=entry_run_id,
        previous_total_compute_wall_s=previous_total,this_continue_wall_s=operation_wall,
        total_compute_wall_s=previous_total+operation_wall,includes_generation_connections_reassignment_and_joint_check=True,
        cooperative_implementation_stage_wall_s=joint_wall if joint_wall!=previous_result.get('cooperative_compute_wall_s')else None,
        generation_stage_wall_s=generated.get('wall_s')if generated!=previous_result.get('cold_mode_feedback',{})else None,
        connection_generation_envelope_wall_s=connected.get('wall_s')if connected!=previous_result.get('air_connection_feedback',{})else None,
        retained_feedback_receipts_may_belong_to_prior_operations=True,
        phase_costs_overlap_and_are_not_summed=True)
    return result


def _optimization_remaining(budget,*,start=False):
    if budget['deadline_s']is None and start:budget['deadline_s']=perf_counter()+budget['wall_s']
    return budget['wall_s']if budget['deadline_s']is None else max(0.,budget['deadline_s']-perf_counter())


def _optimization_makespan_bound(budget,result):
    bound=budget.get('makespan_bound')
    return bound['Cmax_s']if bound is not None and set(bound['task_ids'])==set(result['covered_task_ids'])else None


def continue_plan(station,request,progress=lambda _:None,*,generate_pending=True,allow_temporal_reassignment=True,_optimization_budget=None,mode_strategy=None):
    if _optimization_budget is None:_optimization_budget=dict(wall_s=480.,deadline_s=None)
    started=perf_counter();run=request.get('paper_run_id')
    if not(isinstance(run,str)and re.fullmatch('[0-9a-f]{32}',run)):
        return _continue_plan_impl(station,request,progress,generate_pending=generate_pending,
            allow_temporal_reassignment=allow_temporal_reassignment,optimization_budget=_optimization_budget,mode_strategy=mode_strategy)
    previous=read(station.results_dir/'paper_closed_loop'/run/'result.json')
    result=_continue_plan_impl(station,request,progress,generate_pending=generate_pending,
        allow_temporal_reassignment=allow_temporal_reassignment,optimization_budget=_optimization_budget,mode_strategy=mode_strategy)
    result['optimization_budget']=dict(soft_wall_s=_optimization_budget['wall_s'],
        remaining_s=_optimization_remaining(_optimization_budget),exhausted=_optimization_remaining(_optimization_budget)<=0.,
        atomic_candidate_may_finish_after_deadline=True,whole_continue_hard_wall_limit=False)
    continuation_wall_accounting(result,previous['total_compute_wall_s'],perf_counter()-started,run,previous)
    save(station.results_dir/'paper_closed_loop'/result['run_id']/'result.json',result)
    return result


def _continue_plan_impl(station,request,progress=lambda _:None,*,generate_pending=True,allow_temporal_reassignment=True,optimization_budget,mode_strategy=None):
    started=perf_counter();run=request.get('paper_run_id')
    require(isinstance(run,str)and re.fullmatch('[0-9a-f]{32}',run),'请先执行本次任务分配')
    folder=station.results_dir/'paper_closed_loop'/run;result=read(folder/'result.json')
    binding,_,_=constraint_binding(station)
    require(request.get('algorithm_id')==ID and isinstance(request.get('planning_algorithm_id'),str)and request['planning_algorithm_id']in PLANNERS and
        request['planning_algorithm_id']==result['planning_algorithm_id'],'协同规划算法入口不匹配')
    require(request.get('assignment_id')==result['assignment_id'],'协同规划必须引用本次分配编号')
    require(request.get('planning_profile_id')==result['planning_profile_id']==station.scenario.profile.profile_id and
        request.get('scenario_id')==result['scenario_id']==station.scenario.scenario_id and
        request.get('constraint')==result['constraint']==binding,'场景、轨道、胶路或约束已变更，请重新分配')
    master=read(folder/'master.json');modes=read(folder/'selected_modes.json');paths=read(folder/'transfer_paths.json')
    current_modes,_,_,_,_,_,_=_pool(station)
    require('physical_components'not in result or result['physical_components']==station.paper_physical_components,
        '车身或机器人实体已变化，请重新分配后计算')
    chosen_ids={row['mode_id']for row in result['assignments']}
    saved_modes={m['mode_id']:m for m in modes if m['mode_id']in chosen_ids}
    current_signatures={(m['mode_id'],m['tool_symbol'],fingerprint(m['process']))for m in current_modes}
    require(chosen_ids==set(saved_modes)and all((m['mode_id'],m['tool_symbol'],fingerprint(m['process']))in current_signatures
        for m in saved_modes.values()),
        '已分配模式的实体、源胶路或轨域证据已变化，请重新分配')
    require(fingerprint(dict(profile=result['planning_profile_id'],assignments=result['assignments'],constraint=binding))==result['assignment_id'],
        '保存的任务分配与分配编号不一致')
    expected=sorted((row['robot_id'],row['seam_id'],row['mode_id'],row['order'])for row in result['assignments'])
    actual=sorted((robot,row['task_id'],row['mode_id'],i)for robot,chain in master['robot_chains'].items()for i,row in enumerate(chain,1))
    require(expected==actual,'本次指令的归属、模式或顺序与任务分配不一致')
    source=None;repair_queries=0;initial_queries=0
    result['initial_geometry_queries_this_call']=0
    result['repair_geometry_queries_this_call']=0
    result['learned_controller_called']=False
    result['neural_action_ranking']=neural_action_ranking_summary([])
    def pending_requested_routes():
        result.update(status='pending_air_connections',accepted=False,joint_verified=False,
            replay_ready=False,has_complete_schedule=False,
            new_geometry_queries=initial_queries+repair_queries,
            repair_geometry_queries_this_call=repair_queries,
            next_required_action='先补齐本次所选胶路的完整路线，再计算整批共同时间表')
        save(folder/'result.json',result)
        return result
    # An unresolved, unassigned route must not block timing improvement of
    # the already verified batch. _optimize_cycle checks every assigned route,
    # its directed connections and the complete common-clock evidence.
    if request.get('action')=='paper_optimize_cycle'and not result['assignments']:
        return pending_requested_routes()
    if not (station.scenario.initial_geometry_verified and station.park_valid and
            getattr(station,'scenario_initial_proof_id',None)==station.scenario.scenario_id):
        from current_initial_geometry import verify_initial_state
        source=StationGeometrySource(station,progress)
        initial=verify_initial_state(station,source,progress)
        result['current_initial_geometry']=initial
        initial_queries=0 if initial['reused_same_initial_geometry']else initial['static_queries']+initial['pair_queries']
        result['initial_geometry_queries_this_call']=initial_queries
        if not initial['passed']:
            result.update(status='pending_initial_state_repair',accepted=False,joint_verified=False,new_geometry_queries=initial_queries,
                replay_ready=False,next_required_action='当前车身下初态不满足净距，需调整初态后重新分配')
            save(folder/'result.json',result);return result
    station.scenario.require_initial_geometry(station)
    if request.get('action')=='paper_optimize_cycle':
        return _optimize_cycle(station,request,result,master,modes,paths,current_modes,folder,progress,
            operation_started=started,geometry_source=source,optimization_budget=optimization_budget,mode_strategy=mode_strategy)
    if result.get('verified_incumbent')and not result['unresolved_task_ids']:
        return _publish_selected_incumbent(station,request,result,master,modes,paths,current_modes,folder,progress,
            operation_started=started,repair_geometry_queries=0,geometry_source=source,pending_search_attempted=False)
    if generate_pending and result['unresolved_task_ids']:
        prepared=prepare_pending_routes(station,result,folder,source,progress,current_modes=current_modes,
            mode_strategy=mode_strategy,fleet_pending=request.get('fleet_pending',()))
        source=prepared['geometry_source'];repair_queries=prepared['geometry_queries']
        generated=prepared['generated'];connections=prepared['connections']
        result['neural_action_ranking']=connections['neural_action_ranking']
        result['learned_controller_called']=connections['learned_controller_called']
        bridge_counts=prepared['bridge_counts'];responses=prepared['responses']
        save(folder/'result.json',result)
        if generated['generated_mode_count'] or generated['connected_mode_count'] or connections['initial_connected_task_gain']:
            from paper_closed_loop_shared import plan as reassign
            progress(dict(stage='feedback_reassignment',completed=0,total=1,
                message='将新生成并核验的路线反馈到任务分配，重新计算本次任务归属与顺序'))
            successor=reassign(station,dict(request,action='paper_plan'),progress,prepare_candidates=False,mode_strategy=mode_strategy)
            successor['predecessor_run_id']=run
            successor['cold_mode_feedback']=generated
            successor['air_connection_feedback']=connections
            successor['repair_bridge_attempt_counts']=dict(bridge_counts)
            successor['repair_task_last_attempt_sequence']=dict(result['repair_task_last_attempt_sequence'])
            successor['repair_task_selection']=result['repair_task_selection']
            successor['entry_follow_counterexample_responses']=dict(responses)
            successor['temporal_repair_attempts']=deepcopy(result.get('temporal_repair_attempts',[]))
            successor['temporal_repair_ancestor_assignment_ids']=sorted(
                set(result.get('temporal_repair_ancestor_assignment_ids',[]))|{result['assignment_id']})
            successor['identical_geometry_source_run_ids']=list(dict.fromkeys(
                [*result.get('identical_geometry_source_run_ids',[]),run]))
            save(station.results_dir/'paper_closed_loop'/successor['run_id']/'result.json',successor)
            completed=continue_plan(station,dict(request,paper_run_id=successor['run_id'],
                assignment_id=successor['assignment_id']),progress,generate_pending=False,
                allow_temporal_reassignment=allow_temporal_reassignment,_optimization_budget=optimization_budget,mode_strategy=mode_strategy)
            completed['new_geometry_queries']+=initial_queries+repair_queries
            completed['initial_geometry_queries_this_call']+=initial_queries
            completed['repair_geometry_queries_this_call']+=repair_queries
            neural=neural_action_ranking_summary([completed,result])
            completed.update(neural_action_ranking=neural,learned_controller_called=neural['inference_calls']>0)
            if result.get('verified_incumbent'):
                completed['incumbent_parent_repair_geometry_queries']=repair_queries
            save(station.results_dir/'paper_closed_loop'/completed['run_id']/'result.json',completed)
            return completed
    if result['unresolved_task_ids']:
        return pending_requested_routes()
    if result.get('verified_incumbent'):
        return _publish_selected_incumbent(station,request,result,master,modes,paths,_pool(station)[0],folder,progress,
            operation_started=started,repair_geometry_queries=repair_queries,geometry_source=source,pending_search_attempted=True)
    components=execution_components(result,master,modes,paths);save(folder/'execution_components.json',components)
    capabilities=dict(online_assignment=True,retained_air_graph=True,current_static_sampling=True,
        actual_common_clock=True,temporal_conflict_feedback=True,cold_mode_generation=True,
        verified_short_corridor_generation=True,missing_air_bridge_generation=True,
        temporal_feedback_reassignment=True)
    result.update(continuation_capabilities=capabilities,continuation_requested=True)
    if components['missing_connections'] or not result['assignments']:
        result.update(status='pending_air_connections',continuation_pending=components['missing_connections'],
            new_geometry_queries=initial_queries+repair_queries,
            accepted=False,joint_verified=False,replay_ready=False,has_complete_schedule=False)
        save(folder/'result.json',result);return result
    progress(dict(stage='compose',completed=0,total=4,message='已连接本次全部指令，先检查共同时间候选，再补齐所选候选的静态缺采样'))
    source=source or StationGeometrySource(station,progress)
    inherited_folders=[];inherited_edges={}
    from current_verified_playback import CurrentVerifiedPlayback
    inherited_run_ids=list(dict.fromkeys([*result.get('identical_geometry_source_run_ids',[]),
        *CurrentVerifiedPlayback(station).qualified_current_run_ids()]))
    result['identical_geometry_source_run_ids']=inherited_run_ids
    for old_run in inherited_run_ids:
        if not isinstance(old_run,str)or not re.fullmatch('[0-9a-f]{32}',old_run):continue
        old_folder=station.results_dir/'paper_closed_loop'/old_run
        if not(old_folder/'result.json').exists():continue
        prior=read(old_folder/'result.json')
        if (prior['constraint']!=binding or prior['planning_profile_id']!=result['planning_profile_id']or
            prior.get('physical_components')!=station.paper_physical_components):continue
        inherited_folders.append(old_folder)
        if(old_folder/'static_edges.json').exists():inherited_edges.update(read(old_folder/'static_edges.json'))
    if inherited_edges:
        if(folder/'static_edges.json').exists():inherited_edges.update(read(folder/'static_edges.json'))
        save(folder/'static_edges.json',inherited_edges)
    # A real mutual-collision witness can reject a timing/assignment choice
    # without rechecking every body/self sample of its new air connections.
    # Static qualification is deferred, never inherited from a temporal pass.
    static=dict(status='not_started',geometry_queries=0)
    from schedule_current_execution import CurrentPairGeometry,schedule_execution,schedule_prioritized_reservations
    from process_overlap_seeds import find_process_overlap_seeds
    from publish_current_execution import prepare_publication
    processing_robot_ids=tuple(r for r,chain in components['robot_chains'].items()if chain)
    pair_file=folder/'pair_observations.jsonl';certificate_file=folder/'pair_certificates.jsonl'
    with pair_file.open('a',encoding='utf-8',buffering=1) as pair_stream, \
            certificate_file.open('a',encoding='utf-8',buffering=1) as certificate_stream:
        def certificate_record(row):
            certificate_stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            certificate_stream.flush()
        oracle=CurrentPairGeometry(source,station.scenario.profile,on_certificate_record=certificate_record)
        for observation_file in [*(p/'pair_observations.jsonl'for p in inherited_folders),pair_file]:
            if not observation_file.exists():continue
            with observation_file.open(encoding='utf-8')as stream:
                for line in stream:
                    try:oracle.retain_observation(json.loads(line))
                    except ValueError:continue
        last_pair_progress = perf_counter()
        def observation(row):
            nonlocal last_pair_progress
            if not row['answer'].get('reused_identical_geometry'):
                pair_stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            now = perf_counter()
            scope = row.get('checking_phase') or row.get('feedback_check_scope')
            if scope is not None and now-last_pair_progress >= 2.:
                last_pair_progress = now
                phase = {'screen':'快速排查','full':'全量检查',
                    'held_position_rejection_only':'关胶驻留排查',
                    'coarse_rejection_only':'快速排查',
                    'complete_six_pair_check':'全量检查'}.get(scope,'时序检查')
                index = row.get('candidate_index')
                candidate_label = ('共同加工窗口修复 · ' if row.get('feedback_check_scope') else
                    f'候选 {index+1} · ' if isinstance(index,int) else '')
                progress(dict(stage='common_clock_scan',candidate_index=index,
                    checking_phase=scope,checking_time_s=row['time_s'],
                    new_pair_queries=oracle.queries,reused_pair_queries=oracle.reused,derived_pair_certificates=oracle.derived_certificates,
                    message=f"{candidate_label}{phase}：正在检查 {row['time_s']:.2f} s 的机器人位置；本轮原生查询 {oracle.queries}，精确复用 {oracle.reused}，位移证书 {oracle.derived_certificates}"))
        def overlap_progress(row):
            progress(dict(stage='processing_pairs',completed=row['candidate_index']+1,total=40,message='实际检查对侧任务配对与同时开胶区间；此阶段不代替完整进退场核验'))
        _optimization_remaining(optimization_budget,start=True)
        overlap=find_process_overlap_seeds(components,[],station.scenario.profile,oracle,pair_candidates_per_region=12,
            retained_pairs_per_region=4,joint_candidates=16,maximum_hints=4,wall_seconds=min(120.,_optimization_remaining(optimization_budget)),maximum_fresh_queries=30000,
            on_record=observation,on_candidate=overlap_progress)
        save(folder/'processing_overlap.json',overlap)
        from compose_current_execution import compose_execution
        from sdk_timing_seed import merge_timing_hint_sets
        target=compose_execution(components,[],station.scenario.profile,events_only=True)
        target.update(native_request=dict(shared_profile=station.scenario.profile.to_dict()),
            common_clock=dict(original_events=target['original_events']))
        history=CurrentVerifiedPlayback(station).timing_hints(target)
        components.update(merge_timing_hint_sets(history,overlap))
        result['projected_timing_history']=history['start_delay_hint_sources']
        save(folder/'execution_components.json',components)
        boundary_source=None
        def candidate(row,execution):
            nonlocal boundary_source
            save(folder/f"candidate_{row['candidate_index']:03d}.json",row)
            partial=row.get('phase')=='priority_reservation_stage'
            label='局部时序预约（尚非四机通过）'if partial else'四机共同时间核验'
            progress(dict(stage='partial_reservation'if partial else'common_clock',completed=row['candidate_index']+1,total=96,
                message=f"{label}候选 {row['candidate_index']+1}：{row['pair_result']['status']}，原生查询 {oracle.queries}，精确复用 {oracle.reused}，位移证书 {oracle.derived_certificates}"))
            if row.get('improves_incumbent'):
                save(folder/'best_so_far_execution.json',execution)
            if not partial and row['pair_result']['status']=='conflict' and execution.get('common_clock'):
                # Retain one real counterexample clock for a wider wait-location
                # search; no extra geometry instance or reconstructed animation.
                at=row['pair_result']['witness']['time_s']
                rank=(at/max(row['Cmax_s'],1e-9),-row['Cmax_s'])
                if boundary_source is None or rank>boundary_source[0]:
                    boundary_source=(rank,deepcopy(row),execution['common_clock'])
        assignment_deadline_s=optimization_budget['deadline_s']
        if allow_temporal_reassignment and _optimization_makespan_bound(optimization_budget,result)is not None:
            remaining=_optimization_remaining(optimization_budget)
            assignment_deadline_s=min(assignment_deadline_s,perf_counter()+remaining*.5)
            result['assignment_feedback_budget']=dict(native_soft_wall_s=remaining*.5,
                feedback_reserved_soft_s=remaining*.5,shared_global_deadline_unchanged=True,
                atomic_candidate_may_finish_after_native_deadline=True)
        from prepare_phase_boundary_wait_feedback import processing_intervals
        retained=(_same_assignment_incumbent(station,folder,components)
            if request['planning_algorithm_id']!=PRIORITY_ID else None)
        retained_four=(sum(b-a for a,b in processing_intervals(
            retained['execution']['common_clock']['original_events'],processing_robot_ids))if retained else 0.)
        neural_ranker=None
        if retained and retained_four>=1.-1e-9:
            temporal=dict(retained['pair_result'],selected_execution=retained['execution'],
                geometry_queries=oracle.queries,reused_pair_queries=oracle.reused,
                retained_same_assignment_clock=True)
        elif request['planning_algorithm_id']==PRIORITY_ID:
            seed,order=prioritized_seed(station,components)
            temporal=schedule_prioritized_reservations(components,[],station.scenario.profile,oracle,
                priority_order=order,timing_seed=seed,max_candidates=96,on_record=observation,on_candidate=candidate)
        else:
            from temporal_reservation_policy import make_temporal_proposal_ranker
            neural_ranker=make_temporal_proposal_ranker(station.scenario.profile,oracle,station=station)
            temporal=schedule_execution(components,[],station.scenario.profile,oracle,max_candidates=96,
                on_record=observation,on_candidate=candidate,handoff_for_processing=True,incumbent=retained,
                proposal_ranker=neural_ranker,
                prefer_timing_hints=bool(history['start_delay_hints_s']),
                optimization_deadline_s=assignment_deadline_s,
                makespan_bound_s=_optimization_makespan_bound(optimization_budget,result))
            if temporal.get('selected_execution') is None and boundary_source is not None and perf_counter()<assignment_deadline_s:
                from prepare_phase_boundary_wait_feedback import prepare
                bound_search=dict(temporal,run_id=components['run_id'],profile_id=components['profile_id'])
                variant,feedback=prepare(components,station.scenario.profile.to_dict(),boundary_source[1],bound_search,
                    limit=6,minimum_overlap_s=0.,current_clock=boundary_source[2])
                save(folder/'phase_boundary_feedback.json',feedback)
                if feedback['candidate_count']:
                    retry_folder=folder/'phase_boundary_feedback';retry_folder.mkdir(exist_ok=True)
                    save(retry_folder/'parent_pair_result.json',temporal)
                    save(retry_folder/'execution_components.json',variant)
                    def boundary_candidate(row,execution):
                        save(retry_folder/f"candidate_{row['candidate_index']:03d}.json",row)
                        progress(dict(stage='common_clock',completed=row['candidate_index']+1,total=16,
                            message=f"前序关胶边界修复 {row['candidate_index']+1}：{row['pair_result']['status']}，原生查询 {oracle.queries}，精确复用 {oracle.reused}，位移证书 {oracle.derived_certificates}"))
                        if row.get('improves_incumbent'):save(folder/'best_so_far_execution.json',execution)
                    previous_count=len(temporal['trials'])
                    temporal=schedule_execution(variant,[],station.scenario.profile,oracle,max_candidates=16,
                        on_record=observation,on_candidate=boundary_candidate,optimization_deadline_s=assignment_deadline_s,
                        proposal_ranker=neural_ranker,
                        makespan_bound_s=_optimization_makespan_bound(optimization_budget,result))
                    temporal['phase_boundary_feedback']=dict(feedback,previous_candidate_count=previous_count,
                        current_candidate_count=len(temporal['trials']),
                        source_result_ref='phase_boundary_feedback/parent_pair_result.json',
                        original_motion_preserved=True,additional_geometry_instance_created=False)
        # The ordinary Cmax incumbent remains valid if the finite processing-
        # overlap repair is incomplete.  Do not silently switch the priority method.
        temporal,_=_schedule_processing_window_feedback(station,request,result,components,temporal,folder,progress,
            oracle=oracle,on_record=observation,optimization_budget=optimization_budget,
            assignment_deadline_s=assignment_deadline_s,proposal_ranker=neural_ranker)
        temporal['pair_query_accounting']=dict(native_calls=oracle.queries,exact_reuse=oracle.reused,
            derived_certificates=oracle.derived_certificates,ignored_derived_history=oracle.ignored_derived_history,
            recorded_native_anchors=oracle.recorded_native_anchors,certificate_context_records=oracle.certificate_context_records,
            certificate_records_file=str(certificate_file),scope='this oracle instance; derived answers are not native observations')
        execution=temporal.pop('selected_execution',None);temporal.pop('first_feasible_execution',None)
        save(folder/'pair_result.json',temporal)
        conflicts=temporal.get('discovered_conflict_pairs',[])
        if not conflicts:
            by_pair={}
            for trial in temporal.get('trials',[]):
                pair_result=trial.get('pair_result',{})
                if pair_result.get('status')!='conflict':continue
                witness=pair_result['witness'];key=tuple(sorted((witness['robot_a'],witness['robot_b'])))
                by_pair.setdefault(key,dict(pair=list(key),candidate_index=trial['candidate_index'],time_s=witness['time_s'],
                    source_phase=trial.get('phase'),not_a_whole_plan_verdict=True))
            conflicts=list(by_pair.values())
        result.update(cooperative_compute_wall_s=perf_counter()-started,
            new_geometry_queries=initial_queries+repair_queries+static['geometry_queries']+oracle.queries,
            pair_query_accounting=temporal['pair_query_accounting'],
            temporal_feedback=dict(mode_pair_failures=overlap['mode_pair_failure_feedback'],
                conflict_states=conflicts,waiting_location_feedback=temporal.get('endpoint_hold_feedback',[]),
                partial_reservation_stages=temporal.get('reservation_stages',[]),
                phase_boundary_feedback=temporal.get('phase_boundary_feedback'),
                processing_goal_met=temporal.get('processing_goal_met'),
                reservation_progress_feedback={k:v for k,v in temporal.get('reservation_progress_feedback',{}).items()
                    if k not in ('trials','hold_screens')},
                task_unreachability_proven=False))
        if execution is None:
            result.update(status='pending_temporal_or_route_repair',accepted=False,joint_verified=False,replay_ready=False,has_complete_schedule=False)
            save(folder/'result.json',result)
            if allow_temporal_reassignment and _optimization_remaining(optimization_budget)>0.:
                completed=repair_temporal_assignment(station,request,result,master,modes,temporal,folder,progress,optimization_budget=optimization_budget)
                if completed['run_id']!=result['run_id']:
                    completed['new_geometry_queries']+=result['new_geometry_queries']
                    completed['initial_geometry_queries_this_call']+=initial_queries
                    completed['repair_geometry_queries_this_call']+=repair_queries
                return completed
            return result
        save(folder/'selected_execution.json',execution)
        static=check_selected_static(station,components,source,folder,progress,verified_modes=current_modes)
        result.update(cooperative_compute_wall_s=perf_counter()-started,
            new_geometry_queries=initial_queries+repair_queries+static['geometry_queries']+oracle.queries)
        if static['status']!='complete':
            result.update(status='pending_static_path_repair',accepted=False,joint_verified=False,
                replay_ready=False,has_complete_schedule=False,
                static_failures=[dict(kind=r['kind'],task_id=r['task_id'],robot_id=r['robot_id'],failure=r['failure'])
                    for r in static['components']if r['status']=='failed'])
            save(folder/'result.json',result);return result
        library=dict(physical_components=station.paper_physical_components,
            source_task_references={m['task_id']:m['source_task_reference']for m in modes})
        publication=prepare_publication(execution,temporal,static,components,library)
        publication['summary']['planning_algorithm_id']=request['planning_algorithm_id']
        save(folder/'publication.json',publication)
        proof=assignment_playback_proof(station,publication,result)
        result.update(status='current_assignment_joint_verified',accepted=True,joint_verified=True,replay_ready=True,
            has_complete_schedule=True,verified_playback=proof,makespan_s=proof['makespan_s'],
            execution_scope='only_tasks_assigned_with_complete_entry_and_exit',unassigned_tasks_included=False,
            evidence_source=dict(batch_id=publication['batch_id'],clock_sha256=proof['clock_sha256']))
        save(folder/'result.json',result)
        progress(dict(stage='published',completed=4,total=4,message=f"本次 {len(result['assignments'])} 条任务已完成真实共同时间核验，可播放和导出"))
        return result


def assignment_playback_proof(station,publication,result):
    """Use the same common-clock summary for allocation and catalogue playback."""
    from current_verified_playback import CurrentVerifiedPlayback
    return dict(CurrentVerifiedPlayback(station).summary(data=publication),
        paper_assignment_link=dict(run_id=result['run_id'],assignment_id=result['assignment_id']))


def reuse_exact_static_receipt(source_components,components,receipt,folder,*,proof_dependencies=()):
    """Rebind complete static evidence for identical physical command curves."""
    from current_verified_playback import component_command_fingerprint
    from shutil import copyfile
    require(receipt['status']=='complete'and
        receipt['execution_component_run_id']==source_components['run_id']and
        receipt['profile_id']==source_components['profile_id']==components['profile_id']and
        component_command_fingerprint(source_components)==component_command_fingerprint(components),
        '静态证据复用要求完整来源、相同站位及逐条完全相同的运动指令')
    folder=Path(folder).resolve()
    for item in proof_dependencies:
        target=(folder/item['name']).resolve()
        require(target.is_relative_to(folder),'静态证据依赖超出当前结果目录')
        target.parent.mkdir(parents=True,exist_ok=True);copyfile(item['source_path'],target)
    static=deepcopy(receipt)
    static.update(execution_component_run_id=components['run_id'],assignment_id=components['assignment_id'],
        geometry_queries=0,reused_component_or_pose_count=len(receipt['components']),
        exact_static_reuse=dict(source_receipt_sha256=fingerprint(receipt),source_run_id=source_components['run_id'],
            command_curves_sha256=component_command_fingerprint(components),
            scope='identical command curves under the already checked unchanged scene/profile'))
    save(folder/'selected_static_receipt.json',static)
    return static


def _publish_selected_incumbent(station,request,result,master,modes,paths,current_modes,folder,progress,*,
        operation_started,repair_geometry_queries,geometry_source,pending_search_attempted,validated_incumbent=None):
    """Bind the unchanged accepted motions to this new allocation, without new pair claims."""
    from current_verified_playback import CurrentVerifiedPlayback,component_command_fingerprint
    from publish_current_execution import prepare_publication
    if validated_incumbent is None:
        retained=CurrentVerifiedPlayback(station).incumbent(dict(request,settings=result['settings']),current_modes,
            eligible_task_ids=result['covered_task_ids'],pending_task_ids=result['unresolved_task_ids'])
    else:
        # Reuse the validation from this same allocation operation. Recheck its
        # immutable input files, without reparsing and rebuilding the same clock.
        from hashlib import sha256
        retained=validated_incumbent
        root=CurrentVerifiedPlayback(station).path.parent
        manifest_path=root/'current_incumbent/runtime_manifest.json'
        require(sha256(manifest_path.read_bytes()).hexdigest()==retained['source_reference']['runtime_manifest_sha256'],
            '已验输入清单在本次分配期间发生变化')
        manifest=read(manifest_path)
        for row in manifest['files'].values():
            path=(root/row['path']).resolve()
            require(path.is_relative_to(root.resolve())and path.is_file()and
                path.stat().st_size==row['bytes']and sha256(path.read_bytes()).hexdigest()==row['sha256'],
                '已验输入文件在本次分配期间发生变化')
    require(retained is not None and retained['source_reference']==result['verified_incumbent'],
        '本次分配的已验可行计划来源已变化，请重新分配')
    components=execution_components(result,master,modes,paths)
    require(not components['missing_connections'],'已验可行计划的本次组件存在连接缺口')
    source_execution=retained['execution'];clock=source_execution['common_clock']
    require(component_command_fingerprint(components)==retained['source_reference']['source_component_commands_sha256'],
        '本次分配的实际运动组件与已验来源不同')
    sequence={robot:[op['task_id']for op in chain]for robot,chain in components['robot_chains'].items()}
    controls={k:source_execution[k]for k in('start_delays_s','air_node_waits_s')}
    require(fingerprint(sequence)==retained['source_reference']['source_actual_sequence_sha256']and
        fingerprint(controls)==retained['source_reference']['source_timing_controls_sha256'],
        '本次分配的次序或等待控制与已验来源不同')
    save(folder/'execution_components.json',components)
    edges={ref['edge_id']:ref['receipt']for part in retained['static']['components']for ref in part.get('edge_references',[])}
    save(folder/'static_edges.json',edges)
    static=reuse_exact_static_receipt(retained['components'],components,retained['static'],folder,
        proof_dependencies=retained.get('proof_dependencies',()))
    if static['status']!='complete':
        result.update(status='pending_static_path_repair',accepted=False,joint_verified=False,replay_ready=False,
            new_geometry_queries=result['initial_geometry_queries_this_call']+repair_geometry_queries+static['geometry_queries'])
        save(folder/'result.json',result);return result
    execution=dict(source_execution,execution_component_run_id=components['run_id'],actual_allocation_assignment_id=components['assignment_id'])
    pair=deepcopy(retained['pair'])
    pair.update(geometry_queries=0,reused_pair_queries=0,source_geometry_queries=retained['pair']['geometry_queries'],
        verified_pair_checks_reused=pair['selected_pair_result']['checked_pairs'],incumbent_source=retained['source_reference'])
    library=dict(physical_components=station.paper_physical_components,
        source_task_references={m['task_id']:m['source_task_reference']for m in modes})
    publication=prepare_publication(execution,pair,static,components,library)
    publication['summary']['planning_algorithm_id']=request['planning_algorithm_id']
    publication['summary'].update(reuse_scope='identical current component commands and unchanged accepted native clock',
        source_verified_batch_id=retained['source_reference']['source_batch_id'],
        pair_evidence_kind='unchanged_complete_clock_proof',reused_complete_pair_checks=pair['selected_pair_result']['checked_pairs'])
    for name,value in [('selected_execution.json',execution),('pair_result.json',pair),('publication.json',publication)]:save(folder/name,value)
    proof=assignment_playback_proof(station,publication,result)
    identity=dict(retained['source_reference'],current_run_id=result['run_id'],current_assignment_id=result['assignment_id'],
        current_batch_id=publication['batch_id'],component_commands_identical=True,native_request_and_clock_unchanged=True,
        clock_sha256_unchanged=True,
        actual_sequence=sequence,source_timing_controls=controls,source_rank_fields_preserved=True,
        source_complete_pair_checks=pair['selected_pair_result']['checked_pairs'],new_pair_queries=0,
        pending_repair_geometry_queries=repair_geometry_queries,
        initial_state_geometry_queries=result['initial_geometry_queries_this_call'],
        new_static_queries=static['geometry_queries'],source_cost_is_not_current_compute_time=True)
    save(folder/'incumbent_reuse_receipt.json',identity)
    result.update(status='current_assignment_joint_verified',accepted=True,joint_verified=True,replay_ready=True,
        has_complete_schedule=True,verified_playback=proof,makespan_s=clock['Cmax_s'],
        cooperative_compute_wall_s=perf_counter()-operation_started,
        new_geometry_queries=result['initial_geometry_queries_this_call']+repair_geometry_queries+static['geometry_queries'],
        incumbent_reuse=identity,pending_repair_attempted_this_call=pending_search_attempted,
        pending_tasks_search_not_run_this_call=[]if pending_search_attempted else result['unresolved_task_ids'],
        actual_sequence=sequence,clock_assignment_id=clock['assignment_id'],
        execution_scope='only_tasks_assigned_with_complete_entry_and_exit',unassigned_tasks_included=False,
        evidence_source=dict(batch_id=publication['batch_id'],clock_sha256=clock['clock_sha256'],source_batch_id=retained['source_reference']['source_batch_id']))
    save(folder/'result.json',result)
    progress(dict(stage='published',completed=4,total=4,message='当前输入下的已验可行计划已绑定本次分配，可播放和导出'))
    return result


def _same_assignment_incumbent(station,folder,components):
    """Reuse a current accepted clock only when its exact commands still match."""
    from current_verified_playback import CurrentVerifiedPlayback
    from compose_current_execution import compose_execution
    paths=[folder/name for name in ('publication.json','pair_result.json','selected_execution.json')]
    if not all(p.exists()for p in paths):return None
    publication=CurrentVerifiedPlayback(station).load(path=paths[0])
    if publication is None:return None
    binding=publication['binding']
    if(binding['execution_component_run_id']!=components['run_id']or
        binding['allocation_assignment_id']!=components['assignment_id']):return None
    pair=read(paths[1]);execution=read(paths[2]);clock=execution['common_clock']
    if(not pair.get('pair_schedule_verified')or pair.get('selected_clock_sha256')!=clock['clock_sha256']or
        publication['clock']['clock_sha256']!=clock['clock_sha256']or
        fingerprint(pair)!=publication['pair_result_sha256']):return None
    checked=pair['selected_pair_result']
    if not(checked.get('all_pairs_checked')and checked['checked_pairs']==expected_pair_checks(clock,station.scenario.profile.robot_ids)):return None
    recomposed=compose_execution(components,[],station.scenario.profile,start_delays_s=execution['start_delays_s'],
        air_node_waits_s=execution.get('air_node_waits_s',{}),events_only=True)
    if fingerprint(recomposed['command_chains'])!=clock['command_clock_sha256']:return None
    source=folder/'incumbent'/publication['batch_id'];source.mkdir(parents=True,exist_ok=True)
    save(source/'proof_and_timing.json',dict(pair_result=pair,publication_batch_id=publication['batch_id'],
        clock_sha256=clock['clock_sha256'],start_delays_s=execution['start_delays_s'],
        air_node_waits_s=execution.get('air_node_waits_s',{}),same_current_assignment=True))
    return dict(execution=execution,pair_result=pair)


def _current_processing_overlap(station,components,folder,oracle,on_record,optimization_budget,progress):
    """Refresh pairing proposals after actual commanded paths or times change."""
    path=folder/'processing_overlap.json'
    if not path.exists():return None
    from compose_current_execution import compose_execution
    old=read(path)
    processing_robots={r for r,chain in components['robot_chains'].items()if chain}
    require(old['run_id']==components['run_id']and old['profile_id']==components['profile_id']
        and set(old['execution_robot_ids'])==set(station.scenario.profile.robot_ids)
        and set(old['robot_ids'])==processing_robots,
        '加工配对反例与当前完整指令、名册或场景不一致')
    original=compose_execution(components,[],station.scenario.profile,screening_only=True)
    require(original.get('common_clock')is not None,'当前完整指令缺少共同时间定义')
    current_sha=original['common_clock']['command_clock_sha256']
    if old['source_command_clock_sha256']==current_sha:return old
    remaining=_optimization_remaining(optimization_budget)
    if remaining<=0.:return None
    history=folder/'processing_overlap_history';history.mkdir(exist_ok=True)
    save(history/(fingerprint(old)+'.json'),old)
    progress(dict(stage='processing_pair_refresh',completed=0,total=1,
        message='空程指令或时间已更新，按当前完整指令重新计算加工配对'))
    from process_overlap_seeds import find_process_overlap_seeds
    overlap=find_process_overlap_seeds(components,[],station.scenario.profile,oracle,
        pair_candidates_per_region=12,retained_pairs_per_region=4,joint_candidates=16,maximum_hints=4,
        wall_seconds=min(120.,remaining),maximum_fresh_queries=30000,on_record=on_record,
        on_candidate=lambda row:progress(dict(stage='processing_pairs',completed=row['candidate_index']+1,total=40,
            message='按当前完整指令更新实际加工配对')))
    require(overlap['source_command_clock_sha256']==current_sha,'新加工配对未绑定当前完整指令')
    save(path,overlap)
    return overlap


def _schedule_processing_window_feedback(station,request,result,components,temporal,folder,progress,*,
        oracle,on_record,optimization_budget,assignment_deadline_s,proposal_ranker=None):
    """Service actual same-command processing counterexamples with the existing repair."""
    from schedule_current_execution import schedule_execution
    feedback_serviced=False
    if not (request['planning_algorithm_id']!=PRIORITY_ID and _optimization_remaining(optimization_budget)>0.):
        return temporal,feedback_serviced
    processing_robot_ids=tuple(r for r,chain in components['robot_chains'].items()if chain)
    if len(processing_robot_ids)<2:return temporal,feedback_serviced
    overlap=_current_processing_overlap(station,components,folder,oracle,on_record,optimization_budget,progress)
    if overlap is not None:
        from sdk_timing_seed import merge_timing_hint_sets
        components.update(merge_timing_hint_sets(components,overlap))
    from reservation_progress_feedback import (select_processing_feedback_seed,
        schedule_reserved_processing_feedback)
    import reservation_progress_feedback as processing_core
    from hashlib import sha256
    from prepare_phase_boundary_wait_feedback import processing_intervals
    incumbent_execution=temporal.get('selected_execution')
    current_four=(sum(b-a for a,b in processing_intervals(incumbent_execution['common_clock']['original_events'],processing_robot_ids))
        if incumbent_execution is not None else 0.)
    completion_bound=(incumbent_execution['common_clock']['Cmax_s']if incumbent_execution is not None else
        _optimization_makespan_bound(optimization_budget,result))
    if completion_bound is None:
        from compose_current_execution import compose_execution
        local=compose_execution(components,[],station.scenario.profile,events_only=True)
        completion_bound=sum(chain['completion_time_s']for chain in local['command_chains'].values())
        result['cold_timing_search_horizon']=dict(seconds=completion_bound,
            source='sum_of_actual_complete_chain_durations',feasibility_claimed=False)
    method_revision=sha256(b''.join((Path(processing_core.__file__).parent/name).read_bytes()
        for name in('reservation_progress_feedback.py','sdk_arrival_feedback.py',
            'sdk_phase_arrival.py','sdk_reserved_air.py','temporal_reservation_ranker.py',
            'temporal_reservation_policy.py','neural_temporal/temporal_ranker.npz'))).hexdigest()
    feedback_context=_processing_feedback_context(station,components)
    saved_feedback=_processing_feedback_history(folder,result,feedback_context,method_revision)
    saved_feedback['candidate_sources'].extend(_air_refinement_processing_seeds(folder,feedback_context,station.scenario.profile,
        minimum_overlap_s=max(1.,current_four),incumbent_Cmax_s=completion_bound,
        prefer_shorter_cycle=current_four>=1.-1e-9))
    local_targets=any((t.get('repair_source')or{}).get('local_processing_target')
        for t in temporal.get('trials',[]))
    if components.get('start_delay_hint_sources')or local_targets or saved_feedback['pending_hold_checkpoint']or saved_feedback.get('pending_pair_checkpoint')or saved_feedback['candidate_sources']:
        history=list(result.get('processing_feedback_attempts',[]))
        prior_failures=[read(p)for p in sorted(folder.glob('candidate_*.json'))]
        attempted_choices=[a['choice_id']for a in history if a.get('method_revision')==method_revision
            and a.get('context_sha256')==fingerprint(feedback_context)
            and a['status']not in('new_query_budget_reached','wall_budget_reached','optimization_budget_reached',
                'candidate_budget_reached','hold_candidate_budget_reached')]
        pending=saved_feedback['pending_hold_checkpoint']or saved_feedback.get('pending_pair_checkpoint')
        if pending is not None:
            seed=deepcopy(saved_feedback['pending_seed_source']);seed['trial']=deepcopy(pending['parent'])
        else:
            seed=select_processing_feedback_seed(components,temporal,minimum_overlap_s=max(1.,current_four),
                prefer_shorter_cycle=current_four>=1.-1e-9,incumbent_Cmax_s=completion_bound,
                attempted_choice_ids=attempted_choices,additional_trials=prior_failures,profile=station.scenario.profile)
            for source_seed in saved_feedback['candidate_sources']:
                if source_seed.get('choice_id')in attempted_choices:continue
                candidate_seed=_current_processing_feedback_seed(components,station.scenario.profile,source_seed,
                    minimum_overlap_s=max(1.,current_four),incumbent_Cmax_s=completion_bound,
                    prefer_shorter_cycle=current_four>=1.-1e-9)
                if candidate_seed is not None and(seed is None or candidate_seed['ranking_score']<seed['ranking_score']):seed=candidate_seed
        if seed is not None:
            feedback_serviced=True
            handoff=temporal.get('processing_feedback_handoff')
            if handoff:
                progress(dict(stage='processing_feedback',completed=0,total=1,
                    message='已取得完整可行方案，依据实际冲突立即修复共同加工窗口'))
            feedback_root=folder/'reservation_progress_feedback';feedback_root.mkdir(exist_ok=True)
            attempt_number=len(history)
            feedback_folder=feedback_root/f'attempt_{attempt_number:03d}'
            while feedback_folder.exists():
                attempt_number+=1;feedback_folder=feedback_root/f'attempt_{attempt_number:03d}'
            feedback_folder.mkdir()
            save(feedback_folder/'input_context.json',dict(binding=feedback_context,method_revision=method_revision))
            # Keep old candidate indices and proof provenance separate.
            save(feedback_folder/'retained_incumbent_pair_result.json',
                {k:v for k,v in temporal.items()if k not in ('selected_execution','first_feasible_execution')})
            save(feedback_folder/'seed_source.json',seed)
            def reserved_candidate(row,execution):
                save(feedback_folder/f"candidate_{row['candidate_index']:03d}.json",row)
                if row.get('improves_incumbent'):
                    save(feedback_folder/'selected_execution.json',execution)
                    save(folder/'best_so_far_execution.json',execution)
                elif row['pair_result']['status']=='pending':
                    save(feedback_folder/'pending_exact_execution.json',execution)
                progress(dict(stage='common_clock',completed=row['candidate_index']+1,total=6,
                    message=f"保留共同加工窗口的时序修复 {row['candidate_index']+1}：{row['pair_result']['status']}"))
            from temporal_reservation_policy import make_temporal_proposal_ranker
            neural_ranker=proposal_ranker or make_temporal_proposal_ranker(station.scenario.profile,oracle,station=station)
            temporal=schedule_reserved_processing_feedback(components,station.scenario.profile,oracle,
                seed_trial=seed['trial'],selected_tasks=seed['selected_tasks'],
                incumbent=(dict(execution=incumbent_execution,pair_result=temporal)if incumbent_execution is not None else None),
                makespan_bound_s=completion_bound,
                previous_trials=[*temporal['trials'],*saved_feedback['previous_trials']],
                initial_branch_attempts=saved_feedback['branch_attempts'],initial_hold_screens=saved_feedback['hold_screens'],
                initial_arrival_checks=saved_feedback['arrival_checks'],
                on_arrival_result=lambda row:save(feedback_folder/('arrival_'+fingerprint(
                    [row['parent_clock_sha256'],row['robot_id'],row['task_id']])+'.json'),row),
                pending_hold_checkpoint=pending if pending is not None and pending['schema']=='reserved_processing_pending_hold/v1'else None,
                pending_pair_checkpoint=pending if pending is not None and pending['schema']=='reserved_processing_pending_pair/v1'else None,
                max_candidates=6,max_hold_screens=48,
                minimum_all_robot_processing_overlap_s=max(1.,current_four),max_new_queries=240000,max_wall_s=480.,
                optimization_deadline_s=optimization_budget['deadline_s'],
                proposal_ranker=neural_ranker,
                on_record=on_record,on_candidate=reserved_candidate,
                on_hold_candidate=lambda row:save(feedback_folder/f"hold_{row['candidate_index']:03d}.json",row))
            save(feedback_folder/'feedback_result.json',temporal['reservation_progress_feedback'])
            for pending_kind in('pending_hold_checkpoint','pending_pair_checkpoint'):
                if temporal['reservation_progress_feedback'].get(pending_kind)is not None:
                    save(feedback_folder/(pending_kind+'.json'),temporal['reservation_progress_feedback'][pending_kind])
            history.append(dict(choice_id=seed['choice_id'],source_hint_index=seed['start_delay_hint_index'],
                selection_policy=seed['selection_policy'],prior_four_s=current_four,
                status=temporal['reservation_progress_feedback']['end_reason'],evidence_folder=str(feedback_folder),
                method_revision=method_revision,context_sha256=fingerprint(feedback_context)))
            result['processing_feedback_attempts']=history
            save(folder/'result.json',result)
            if handoff is not None:
                temporal['processing_feedback_handoff']=handoff
            temporal['geometry_queries']=oracle.queries
            temporal['reused_pair_queries']=oracle.reused
            if not temporal.get('processing_goal_met',False):
                progress(dict(stage='processing_feedback',completed=1,total=1,
                    message=('本轮共同加工窗口尚未修复，保留原已验时间表'if incumbent_execution is not None else
                        '本轮共同加工窗口尚未修复，保存当前任务次序和实际反例继续求解')))
                if (handoff and temporal.get('selected_execution')is not None and
                    handoff['remaining_candidate_budget']>0 and _optimization_remaining(optimization_budget)>0.):
                    progress(dict(stage='common_clock',completed=0,total=handoff['remaining_candidate_budget'],
                        message='共同加工窗口尚未修复，继续优化已验时间表'))
                    prior_feedback=temporal['reservation_progress_feedback']
                    temporal=schedule_execution(components,[],station.scenario.profile,oracle,
                        max_candidates=handoff['remaining_candidate_budget'],
                        proposal_ranker=neural_ranker,
                        incumbent=dict(execution=temporal['selected_execution'],pair_result=temporal),
                        on_record=on_record,on_candidate=lambda row,execution:save(
                            feedback_folder/f"resume_candidate_{row['candidate_index']:03d}.json",row),
                        optimization_deadline_s=assignment_deadline_s,
                        makespan_bound_s=_optimization_makespan_bound(optimization_budget,result))
                    temporal['processing_feedback_handoff']=dict(handoff,resumed_after_incomplete_feedback=True)
                    temporal['reservation_progress_feedback']=prior_feedback
                    temporal['processing_goal_met']=sum(b-a for a,b in processing_intervals(
                        temporal['selected_execution']['common_clock']['original_events'],processing_robot_ids))>=1.-1e-9
            temporal['temporal_neural_ranking']=neural_ranker.summary()
    return temporal,feedback_serviced


def _optimize_cycle(station,request,result,master,modes,paths,current_modes,folder,progress,*,
        operation_started,geometry_source,optimization_budget,mode_strategy=None):
    """Improve verified timing and feed unresolved conflicts back to allocation."""
    from current_verified_playback import CurrentVerifiedPlayback,component_command_fingerprint
    from schedule_current_execution import CurrentPairGeometry,schedule_execution
    from publish_current_execution import prepare_publication,overlap_statistics
    require(request['planning_algorithm_id']==ID,'当前协同方法尚未接入节拍优化')
    require(request.get('seam_ids')==result['requested_task_ids']and request.get('settings',{})==result['settings'],
        '胶路选择或算法设置已变化，请重新分配')
    components=execution_components(result,master,modes,paths)
    require(result['assignments']and not components['missing_connections'],'请先补齐本次分配的完整进退场路径')
    publication_path=folder/'publication.json';store=CurrentVerifiedPlayback(station)
    publication=store.load(path=publication_path)if publication_path.exists()else None
    require(not publication_path.exists()or publication is not None,'本次已验时间表的场景绑定已变化')
    retained=_same_assignment_incumbent(station,folder,components)if publication is not None else None
    binding_geometry_queries=0
    if retained is None:
        source=store.incumbent(dict(request,settings=result['settings']),current_modes,
            eligible_task_ids=result['covered_task_ids'],pending_task_ids=result['unresolved_task_ids'])
        require(source is not None and source['source_reference']==result.get('verified_incumbent'),
            '无法取得本次分配的完整已验时间表，请先完成协同核验')
        require(component_command_fingerprint(components)==source['source_reference']['source_component_commands_sha256'],
            '本次分配的实际运动组件与已验来源不同')
        sequence={robot:[op['task_id']for op in chain]for robot,chain in components['robot_chains'].items()}
        controls={k:source['execution'][k]for k in('start_delays_s','air_node_waits_s')}
        require(fingerprint(sequence)==source['source_reference']['source_actual_sequence_sha256']and
            fingerprint(controls)==source['source_reference']['source_timing_controls_sha256'],
            '本次分配的次序或等待控制与已验来源不同')
        if publication is None:
            result=_publish_selected_incumbent(station,request,result,master,modes,paths,current_modes,folder,progress,
                operation_started=operation_started,repair_geometry_queries=0,geometry_source=geometry_source,
                pending_search_attempted=False)
            require(result.get('joint_verified')is True,'本次分配尚未取得完整已验时间表')
            binding_geometry_queries=result['new_geometry_queries']-result['initial_geometry_queries_this_call']
            publication=store.load(path=publication_path)
        require(publication is not None and publication['clock']==source['execution']['common_clock'],
            '本次时间表已改变，不能回退到包内已验时间表')
        execution=read(folder/'selected_execution.json');pair=read(folder/'pair_result.json')
        expected_execution=dict(source['execution'],execution_component_run_id=components['run_id'],
            actual_allocation_assignment_id=components['assignment_id'])
        require(execution==expected_execution and pair['selected_pair_result']==source['pair']['selected_pair_result'],
            '本次原生时间表或完整机对证明与严格已验来源不同')
        retained=dict(execution=execution,pair_result=pair)
    execution=retained['execution'];pair=retained['pair_result'];clock=execution['common_clock']
    static=read(folder/'selected_static_receipt.json');saved_components=read(folder/'execution_components.json')
    binding=publication['binding'];checked=pair['selected_pair_result']
    require(binding['execution_component_run_id']==components['run_id']and
        binding['allocation_assignment_id']==components['assignment_id']and
        component_command_fingerprint(saved_components)==component_command_fingerprint(components)and
        execution['execution_component_run_id']==components['run_id']and publication['clock']==clock and
        pair['status']=='pair_schedule_complete'and pair['pair_schedule_verified']and
        pair['selected_clock_sha256']==clock['clock_sha256']and fingerprint(pair)==publication['pair_result_sha256']and
        checked['all_pairs_checked']and checked['checked_pairs']==expected_pair_checks(clock,station.scenario.profile.robot_ids)and
        static['status']=='complete'and static['execution_component_run_id']==components['run_id']and
        fingerprint(static)==binding['static_result_sha256'],
        '当前分配的完整路径、静态证明或完整机对时间证明绑定不一致')
    library=dict(physical_components=station.paper_physical_components,
        source_task_references={m['task_id']:m['source_task_reference']for m in modes})
    # The independent clock has been compared in full. Drop the cache reference
    # as well, before constructing the next dense four-arm timeline.
    getattr(station,'verified_clock_cache',{}).pop(str(publication_path),None)
    del publication,saved_components
    # The existing publisher also checks bridge identities and current rail bounds.
    prepare_publication(execution,pair,static,components,library)
    # All descendants with this exact task coverage must compete against the
    # feasible parent. Otherwise a reallocation can spend a whole physical
    # check proving a longer clock that cannot replace this accepted plan.
    optimization_budget['makespan_bound']=dict(task_ids=sorted(result['covered_task_ids']),
                                              Cmax_s=execution['common_clock']['Cmax_s'])
    # Each search domain gets a fresh call budget. A pending allocation can
    # otherwise consume every spatial-search call, leaving air refinement
    # unreachable even while its separate timing calls continue to execute.
    stages={None:'joint_timing','joint_timing':'air_paths',
            'air_paths':'execution_options','execution_options':'joint_timing'}
    from sdk_air_refinement import critical_return_arm,exit_transit_anchor
    # An interior home visit on the limiting chain changes the durations
    # used in time repair. Try the shorter path before searching old offsets.
    parent_clock=execution['common_clock']['clock_sha256']
    # A time edit creates a new digest even when the same return still exists.
    # Give the other domains a turn before another return probe.
    repair_return_first=(result.get('optimization_last_stage') in (None,'joint_timing')
                         and result.get('return_probe_clock')!=parent_clock
                         and (critical_return_arm(components,execution) is not None
                              or exit_transit_anchor(components,execution) is not None))
    if repair_return_first:result['return_probe_clock']=parent_clock
    stage='air_paths' if repair_return_first else stages[result.get('optimization_last_stage')]
    timing_first=stage=='joint_timing';options_first=stage=='execution_options'
    result['optimization_last_stage']=stage
    progress(dict(stage='optimization_search_domain',search_domain=stage,
                  message='本轮优化搜索：'+stage))
    save(folder/'result.json',result)
    # Refine actual gun-off paths first; the helper commits only a complete
    # static and full-roster common-clock improvement. Otherwise keep timing search.
    _optimization_remaining(optimization_budget,start=True)
    from sdk_air_refinement import refine_current_cycle
    source_geometry=geometry_source or StationGeometrySource(station,progress)
    group=result.get('group_retiming')
    # Redistribute existing gun-off reservations once per verified clock.
    # Keep critical home-return correction ahead of fixed-path retiming.
    if (not repair_return_first and current_modes and execution.get('air_node_waits_s')
            and result.get('reservation_window_clock')!=parent_clock):
        from sdk_group_runtime import retime_group
        updated=retime_group(station,result,master,modes,paths,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'],blocks=True)
        if updated is not None:return updated
        result['reservation_window_clock']=parent_clock
        save(folder/'result.json',result)
    # A shortened transfer can expose a different limiting gap. Let the
    # following round compare these residual capacities before changing
    # ownership, then return to the usual domain rotation.
    last_gap = result.get('tail_refinement',{})
    residual_gap = last_gap.get('shared_gap_s') and (options_first or
            (timing_first and not last_gap.get('released_holds') and execution.get('air_node_waits_s')))
    mixed_start = timing_first and last_gap.get('offset_overlap_s') and any(execution['start_delays_s'].values())
    if not repair_return_first and (stage=='air_paths' or residual_gap or mixed_start) and current_modes and components['robot_chains']:
        from sdk_tail_runtime import refine_suffix
        updated=refine_suffix(station,result,master,modes,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'],
            terminal=True,retime=True,shared_gap=True)
        if updated is not None:return updated
    align=bool(timing_first and group and
               group.get('final_clock_sha256')==execution['common_clock']['clock_sha256'] and
               group.get('proposal',{}).get('group') and
               {'critical','anchor'} <= group['proposal'].keys())
    retime_terminal = (stage in ('joint_timing','air_paths') and not align
                       and bool(result.get('tail_refinement')) and
                       not result['tail_refinement'].get('concurrent_exit'))
    paired=bool(options_first and result.get('tail_refinement',{}).get('concurrent_exit'))
    if (timing_first and not align and current_modes and components['robot_chains']
            and sum(bool(v) for v in execution.get('air_node_waits_s',{}).values())>=2):
        from sdk_group_runtime import retime_group
        updated=retime_group(station,result,master,modes,paths,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'],split=True)
        if updated is not None:return updated
    if (options_first or retime_terminal) and current_modes and components['robot_chains']:
        from sdk_tail_runtime import refine_suffix
        successor=refine_suffix(station,result,master,modes,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'],terminal=True,
            retime=retime_terminal or paired,paired=paired)
        if successor is not None:return successor
    if (options_first or align) and current_modes and components['robot_chains']:
        from sdk_group_runtime import retime_group
        updated=retime_group(station,result,master,modes,paths,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'],align=align)
        if updated is not None:return updated
    if not repair_return_first and stage=='air_paths' and current_modes and components['robot_chains']:
        from sdk_tail_runtime import refine_suffix
        successor=refine_suffix(station,result,master,modes,components,execution,static,pair,library,
            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'])
        if successor is not None:return successor
    from sdk_transfer_runtime import try_transfer
    def transfer_from(pool):
        if not pool:return None
        return try_transfer(station,result,master,modes,pool,components,execution,static,library,
                            folder,source_geometry,progress,deadline_s=optimization_budget['deadline_s'])
    if timing_first or options_first:
        transferred=transfer_from(current_modes)
        if transferred is not None:return transferred
    # A failed shortcut is itself a reason to try another execution option.
    # Do not require a previous spatial success before this branch can run:
    # that would keep a fixed-path timing deadlock outside the closed loop.
    if options_first:
        from sdk_candidate_expansion import expand_current_options
        expansion=expand_current_options(station,result,components,execution,folder,source_geometry,progress,
            optimization_budget=optimization_budget,mode_strategy=mode_strategy)
        result['execution_candidate_expansion']=expansion
        binding_geometry_queries+=expansion.get('geometry_queries',0)
        result['new_geometry_queries']=result['initial_geometry_queries_this_call']+binding_geometry_queries
        save(folder/'result.json',result)
        if expansion['candidate_set_changed']and _optimization_remaining(optimization_budget)>0.:
            refreshed=_pool(station)[0]
            transferred=transfer_from(refreshed)
            if transferred is not None:return transferred
            from paper_closed_loop_shared import plan as reassign
            proposal=reassign(station,dict(request,action='paper_plan'),progress,
                retain_verified_incumbent=False,prepare_candidates=False)
            proposal_folder=station.results_dir/'paper_closed_loop'/proposal['run_id']
            save(folder/'numeric_candidate_master.json',read(proposal_folder/'master.json'))
            challenged=challenge_numeric_assignment(station,request,result,master,modes,paths,refreshed,folder,progress,
                operation_started=operation_started,geometry_source=source_geometry,optimization_budget=optimization_budget,
                proposed_result=proposal,mode_strategy=mode_strategy)
            if challenged is not None:
                challenged['execution_candidate_expansion']=expansion
                expansion['adopted_new_allocation']=challenged['assignment_id']!=result['assignment_id']
                save(station.results_dir/'paper_closed_loop'/challenged['run_id']/'result.json',challenged)
                return challenged
        # Service one missing execution choice before resuming an allocation
        # on the old mode pool. A pending successor must not consume every
        # execution-options call while alternative arms remain unexamined.
        if _optimization_remaining(optimization_budget)>0.:
            if result.get('numeric_candidate_feedback',{}).get('status')in('pending','pending_optimization'):
                resumed=challenge_numeric_assignment(station,request,result,master,modes,paths,current_modes,folder,progress,
                    operation_started=operation_started,geometry_source=source_geometry,optimization_budget=optimization_budget,
                    mode_strategy=mode_strategy)
                if resumed is not None:return resumed
            if result.get('closed_loop_assignment_feedback',{}).get('search_status')=='pending':
                resumed=challenge_verified_assignment(station,request,result,master,modes,dict(trials=[]),folder,progress,
                    optimization_budget=optimization_budget)
                if resumed is not None:return resumed
    if not timing_first:
        refined=refine_current_cycle(station,result,master,modes,paths,components,execution,static,folder,
            source_geometry,progress,optimization_budget=optimization_budget,
            operation_started=operation_started,binding_geometry_queries=binding_geometry_queries)
        if refined is not None:return refined
        binding_geometry_queries+=result.get('air_refinement_feedback',{}).get('geometry_queries',0)
    root=folder/'cycle_optimization';root.mkdir(exist_ok=True)
    attempt_index=0
    while(root/f'attempt_{attempt_index:03d}').exists():attempt_index+=1
    attempt=root/f'attempt_{attempt_index:03d}';attempt.mkdir()
    save(attempt/'execution_components.json',components)
    save(attempt/'incumbent_pair_result.json',pair)
    save(attempt/'selected_static_receipt.json',static)
    source_geometry=geometry_source or StationGeometrySource(station,progress)
    certificate_file=attempt/'pair_certificates.jsonl'
    with(attempt/'pair_observations.jsonl').open('a',encoding='utf-8',buffering=1)as pair_stream, \
            certificate_file.open('a',encoding='utf-8',buffering=1)as certificate_stream:
        def certificate_record(row):
            certificate_stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            certificate_stream.flush()
        oracle=CurrentPairGeometry(source_geometry,station.scenario.profile,on_certificate_record=certificate_record)
        from temporal_reservation_policy import make_temporal_proposal_ranker
        neural_ranker=make_temporal_proposal_ranker(station.scenario.profile,oracle,station=station)
        for observation_file in [folder/'pair_observations.jsonl',*sorted(root.glob('*/pair_observations.jsonl'))]:
            if not observation_file.exists():continue
            with observation_file.open(encoding='utf-8')as stream:
                for line in stream:
                    oracle.retain_observation(json.loads(line))
        last_progress=perf_counter()
        def observation(row):
            nonlocal last_progress
            if not row['answer'].get('reused_identical_geometry'):
                pair_stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            if perf_counter()-last_progress>=2.:
                last_progress=perf_counter()
                progress(dict(stage='common_clock_scan',new_pair_queries=oracle.queries,
                    reused_pair_queries=oracle.reused,derived_pair_certificates=oracle.derived_certificates,
                    message=f"加工节拍核验：原生查询 {oracle.queries}，精确复用 {oracle.reused}，位移证书 {oracle.derived_certificates}"))
        def candidate(row,candidate_execution):
            save(attempt/f"candidate_{row['candidate_index']:03d}.json",row)
            if row.get('improves_incumbent'):save(attempt/'best_so_far_execution.json',candidate_execution)
            progress(dict(stage='common_clock',completed=row['candidate_index']+1,total=96,
                message=f"加工节拍候选 {row['candidate_index']+1}：{row['pair_result']['status']}"))
        _optimization_remaining(optimization_budget,start=True)
        temporal=dict(retained['pair_result'],selected_execution=retained['execution'],retained_same_assignment_clock=True)
        # Use measured completion slack and optional geometry-matched history
        # before repeating an unrelated synchronization search. Every hint is
        # still evaluated by the ordinary full-roster geometric gate.
        timing_reference=request.get('numeric_timing_reference')
        from sdk_timing_seed import project_timing_seed
        from sdk_slack_overlap import (propose_slack_overlap_seeds,propose_priority_exchange_seeds,
            propose_joint_phase_seeds,propose_local_processing_alignment)
        retained_processing_overlap=overlap_statistics(retained['execution']['common_clock'])['glue_on']['all_robot_s']
        numeric_hints=[]if timing_reference is None else[project_timing_seed(timing_reference,retained['execution'])]
        numeric_hints.extend(propose_joint_phase_seeds(retained['execution'],
            minimum_overlap_s=retained_processing_overlap,maximum_seeds=6))
        numeric_hints.extend(propose_priority_exchange_seeds(retained['execution'],
            minimum_overlap_s=retained_processing_overlap,maximum_seeds=2))
        numeric_hints.extend(propose_slack_overlap_seeds(retained['execution'],
            minimum_overlap_s=max(1.,retained_processing_overlap+.025),maximum_seeds=4))
        numeric_hints.extend(propose_local_processing_alignment(retained['execution'],
            completion_bound_s=retained['execution']['common_clock']['Cmax_s'],
            minimum_overlap_s=max(1.,retained_processing_overlap+.025),maximum_seeds=4))
        if retained_processing_overlap>0 and _optimization_remaining(optimization_budget)>0:
            from sdk_paired_windows import paired_windows,screen_paired_windows
            proposals=paired_windows(retained['execution'],
                completion_bound_s=retained['execution']['common_clock']['Cmax_s'],
                maximum_seeds=512,deadline_s=optimization_budget['deadline_s'])
            paired,screen=screen_paired_windows(components,proposals,oracle,
                deadline_s=optimization_budget['deadline_s'],on_record=observation)
            result['paired_window_screen']=screen
            numeric_hints.extend(paired)
            if timing_first and screen.get('conflict_pairs') and _optimization_remaining(optimization_budget)>0.:
                from sdk_exchange_runtime import challenge_exchange
                exchanged=challenge_exchange(station,result,components,execution,static,master,modes,
                    screen,library,oracle,neural_ranker,attempt,progress,observation,optimization_budget['deadline_s'])
                if exchanged is not None:
                    exchanged['new_geometry_queries']+=binding_geometry_queries
                    exchanged['cooperative_compute_wall_s']=perf_counter()-operation_started
                    save(station.results_dir/'paper_closed_loop'/exchanged['run_id']/'result.json',exchanged)
                    return exchanged
        # Different wait maps share the trained temporal policy, not one
        # fabricated common wait map. Exact releases and source targets remain
        # bound to each candidate. Risk orders queries; it grants no acceptance.
        for hint in numeric_hints:
            if hint.get('selected_tasks')and hint.get('source_clock_sha256'):
                neural_ranker.order_release_hints(components,
                    [dict(start_delays_s=hint['start_delays_s'],source=hint)],hint['air_node_waits_s'],
                    completion_bound_s=retained['execution']['common_clock']['Cmax_s'])
        numeric_hints.sort(key=lambda h:(
            h.get('temporal_neural_ranking',{}).get('expected_search_priority',float('inf')),
            h.get('predicted_Cmax_s',float('inf')),-h.get('predicted_all_robot_processing_s',0.)))
        result['numeric_seed_neural_ordering']=neural_ranker.summary()
        previous_hints=list(components.get('start_delay_hints_s',[]))
        previous_waits=list(components.get('start_air_node_wait_hints_s',[]))
        previous_sources=list(components.get('start_delay_hint_sources',[]))
        previous_waits.extend({}for _ in range(len(previous_hints)-len(previous_waits)))
        previous_sources.extend({}for _ in range(len(previous_hints)-len(previous_sources)))
        components.update(start_delay_hints_s=[h['start_delays_s']for h in numeric_hints]+previous_hints,
            start_air_node_wait_hints_s=[h['air_node_waits_s']for h in numeric_hints]+previous_waits,
            start_delay_hint_sources=numeric_hints+previous_sources)
        save(attempt/'execution_components.json',components)
        numeric_deadline=min(optimization_budget['deadline_s'],
            perf_counter()+max(1.,_optimization_remaining(optimization_budget)*.5))
        # Leave actual expansion slots after numeric hints, rather than filling
        # the whole pilot budget before the neural repair frontier can run.
        temporal=schedule_execution(components,[],station.scenario.profile,oracle,max_candidates=24,
            proposal_ranker=neural_ranker,
            incumbent=retained,on_record=observation,on_candidate=candidate,
            optimization_deadline_s=numeric_deadline,
            minimum_all_robot_processing_overlap_s=retained_processing_overlap,
            makespan_bound_s=_optimization_makespan_bound(optimization_budget,result),
            prefer_timing_hints=True,handoff_for_processing=True)
        if temporal.get('selected_execution')is not None:
            retained=dict(execution=temporal['selected_execution'],
                pair_result={k:v for k,v in temporal.items()if k!='selected_execution'})
        temporal,feedback_serviced=_schedule_processing_window_feedback(station,request,result,components,temporal,folder,progress,
            oracle=oracle,on_record=observation,optimization_budget=optimization_budget,
            assignment_deadline_s=optimization_budget['deadline_s'],proposal_ranker=neural_ranker)
        # The same-command witnessed repair gets the fresh budget before an
        # allocation challenge or ordinary wait-reduction search. The complete
        # incumbent is retained without rechecking its unchanged whole clock.
        if not feedback_serviced and _optimization_remaining(optimization_budget)>0.:
            challenged=challenge_numeric_assignment(station,request,result,master,modes,paths,current_modes,folder,progress,
                operation_started=operation_started,geometry_source=source_geometry,optimization_budget=optimization_budget,
                mode_strategy=mode_strategy)
            if challenged is not None:return challenged
            temporal=schedule_execution(components,[],station.scenario.profile,oracle,max_candidates=96,
                proposal_ranker=neural_ranker,
                incumbent=retained,on_record=observation,on_candidate=candidate,
                minimum_all_robot_processing_overlap_s=retained_processing_overlap,
                optimization_deadline_s=optimization_budget['deadline_s'],
                makespan_bound_s=_optimization_makespan_bound(optimization_budget,result))
    temporal['pair_query_accounting']=dict(native_calls=oracle.queries,exact_reuse=oracle.reused,
        derived_certificates=oracle.derived_certificates,ignored_derived_history=oracle.ignored_derived_history,
        recorded_native_anchors=oracle.recorded_native_anchors,certificate_context_records=oracle.certificate_context_records,
        certificate_records_file=str(certificate_file),scope='this oracle instance; derived answers are not native observations')
    selected=temporal.pop('selected_execution',None);temporal.pop('first_feasible_execution',None)
    save(attempt/'pair_result.json',temporal)
    require(selected is not None,'节拍搜索未保留原完整已验时间表')
    save(attempt/'selected_execution.json',selected)
    def score(value):
        overlap=overlap_statistics(value['common_clock'])['glue_on']
        wait=sum(value['start_delays_s'].values())+sum(seconds for owners in value.get('air_node_waits_s',{}).values()
            for nodes in owners.values()for seconds in nodes.values())
        return (round(value['common_clock']['Cmax_s'],9),-round(overlap['all_robot_s'],9),
            -round(overlap['at_least_two_s'],9),round(wait,9))
    before=score(execution);after=score(selected)
    improved=selected['common_clock']['clock_sha256']!=clock['clock_sha256']and after<before
    chosen=selected if improved else execution;after=score(chosen)
    summary=dict(status='improved'if improved else'incumbent_retained',attempt=attempt.name,
        source_clock_sha256=clock['clock_sha256'],selected_clock_sha256=chosen['common_clock']['clock_sha256'],
        before_Cmax_s=clock['Cmax_s'],after_Cmax_s=chosen['common_clock']['Cmax_s'],
        robot_count=len(station.scenario.profile.robot_ids),
        before_all_robot_s=-before[1],after_all_robot_s=-after[1],new_pair_queries=oracle.queries,reused_pair_queries=oracle.reused,
        pair_query_accounting=temporal['pair_query_accounting'],
        temporal_neural_ranking=temporal.get('temporal_neural_ranking'),
        search_stopped_by_query_budget=temporal.get('search_stopped_by_query_budget',False),
        processing_feedback_serviced=feedback_serviced,
        processing_feedback_end_reason=temporal.get('reservation_progress_feedback',{}).get('end_reason'))
    if len(station.scenario.profile.robot_ids)==4:
        summary.update(before_T4_s=-before[1],after_T4_s=-after[1])
    save(attempt/'summary.json',summary)
    if improved:
        require(selected['execution_component_run_id']==components['run_id'],'新时间表不属于本次分配')
        publication=prepare_publication(selected,temporal,static,components,library)
        publication['summary']['planning_algorithm_id']=request['planning_algorithm_id']
        save(attempt/'publication.json',publication)
        prior_source={key:result[key]for key in('verified_incumbent','incumbent_reuse')if key in result}
        if prior_source:save(attempt/'prior_source_reuse.json',prior_source)
        # No canonical proof is replaced until the new clock passes the complete gate.
        save(folder/'selected_execution.json',selected);save(folder/'pair_result.json',temporal)
        save(folder/'publication.json',publication)
        proof=assignment_playback_proof(station,publication,result)
        result.pop('verified_incumbent',None);result.pop('incumbent_reuse',None)
        result.update(status='current_assignment_joint_verified',accepted=True,joint_verified=True,replay_ready=True,
            has_complete_schedule=True,verified_playback=proof,makespan_s=proof['makespan_s'],
            assignment_source='current_assignment_with_computed_clock',selected_feasible_Cmax_s=proof['makespan_s'],
            clock_assignment_id=selected['common_clock']['assignment_id'],
            evidence_source=dict(batch_id=publication['batch_id'],clock_sha256=proof['clock_sha256']))
    result.update(cycle_optimization=summary,cooperative_compute_wall_s=perf_counter()-operation_started,
        new_geometry_queries=result['initial_geometry_queries_this_call']+binding_geometry_queries+oracle.queries,
        pair_query_accounting=temporal['pair_query_accounting'],
        pending_repair_attempted_this_call=False,pending_tasks_search_not_run_this_call=result['unresolved_task_ids'])
    if not improved and _optimization_remaining(optimization_budget)>0.:
        challenged=challenge_verified_assignment(station,request,result,master,modes,temporal,folder,progress,
            optimization_budget=optimization_budget)
        if challenged is not None:return challenged
    progress(dict(stage='published'if improved else'cycle_optimization_complete',completed=1,total=1,
        message='新加工节拍已通过全部机间核验'if improved else'本轮未找到更优完整节拍，保留当前已验时间表'))
    return result


def challenge_verified_assignment(station,request,parent,master,modes,temporal,folder,progress,*,optimization_budget):
    """Keep the feasible parent while solving a witnessed alternative assignment."""
    from paper_temporal_feedback import repair_choices
    require(parent.get('accepted')and parent.get('joint_verified')and parent.get('replay_ready'),
        '任务重排需要当前已验完整时间表')
    context=dict(parent_run_id=parent['run_id'],parent_assignment_id=parent['assignment_id'],
        profile_id=parent['planning_profile_id'],constraint_sha256=fingerprint(parent['constraint']),
        requested_task_ids=parent['requested_task_ids'])
    previous=parent.get('closed_loop_assignment_feedback',{})
    successor=previous.get('successor_run_id')if previous.get('context')==context else None
    before=deepcopy(parent)
    if successor and previous.get('search_status')=='pending':
        child_folder=station.results_dir/'paper_closed_loop'/successor
        child=read(child_folder/'result.json')
        require(child['predecessor_run_id']==parent['run_id']and child['constraint']==parent['constraint']
            and child['planning_profile_id']==parent['planning_profile_id'],
            '待续任务重排不属于当前场景与分配')
        progress(dict(stage='temporal_feedback_reassignment',completed=0,total=1,
            message='保留原已验时间表，续算上次冲突反馈产生的任务顺序'))
        child=continue_plan(station,dict(request,action='paper_continue',paper_run_id=child['run_id'],
            assignment_id=child['assignment_id']),progress,generate_pending=False,
            allow_temporal_reassignment=False,_optimization_budget=optimization_budget)
    else:
        tried={row['choice_id']for row in parent.get('temporal_repair_attempts',[])}
        if not any(choice['choice_id']not in tried for choice in repair_choices(parent,master,modes,temporal)):
            return None
        child=repair_temporal_assignment(station,request,parent,master,modes,temporal,folder,progress,
            optimization_budget=optimization_budget)
        if child['run_id']==before['run_id']:return child
    saved_parent=read(folder/'result.json');parent=deepcopy(before)
    for key in ('temporal_repair_attempts','temporal_repair_successor_run_id','temporal_repair_successor_status',
            'temporal_repair_status','remaining_feedback_choice_count'):
        if key in saved_parent:parent[key]=saved_parent[key]
    qualified=bool(child.get('accepted')and child.get('joint_verified')and child.get('replay_ready'))
    same_scope=(child['planning_profile_id']==before['planning_profile_id']and child['constraint']==before['constraint']
        and child['requested_task_ids']==before['requested_task_ids']
        and set(before['covered_task_ids'])<=set(child['covered_task_ids']))
    complete=qualified and same_scope
    def score(result):
        glue=result['verified_playback']['motion_overlap']['glue_on']
        return (-result['covered_count'],round(result['makespan_s'],9),
            -round(glue['all_robot_s'],9),-round(glue['at_least_two_s'],9))
    improved=complete and score(child)<score(before)
    search_status=('improved'if improved else'no_improvement'if complete else'rejected_scope'if qualified else'pending')
    feedback=dict(context=context,successor_run_id=child['run_id'],successor_assignment_id=child['assignment_id'],
        successor_status=child['status'],successor_joint_verified=complete,search_status=search_status,
        parent_Cmax_s=before['makespan_s'],successor_Cmax_s=child.get('makespan_s')if complete else None,
        original_feasible_parent_retained=True)
    parent['closed_loop_assignment_feedback']=feedback
    save(folder/'result.json',parent)
    if improved:
        child['feedback_parent_geometry_queries_this_call']=before.get('new_geometry_queries',0)
        child['new_geometry_queries']+=before.get('new_geometry_queries',0)
        child['closed_loop_assignment_feedback']=feedback
        child['cycle_optimization']=dict(status='improved',scope='actual_conflict_feedback_reassignment',
            before_Cmax_s=before['makespan_s'],after_Cmax_s=child['makespan_s'],
            before_all_robot_s=before['verified_playback']['motion_overlap']['glue_on']['all_robot_s'],
            after_all_robot_s=child['verified_playback']['motion_overlap']['glue_on']['all_robot_s'],
            robot_count=len(station.scenario.profile.robot_ids),candidate_run_id=child['run_id'])
        save(station.results_dir/'paper_closed_loop'/child['run_id']/'result.json',child)
        progress(dict(stage='published',completed=1,total=1,message='冲突反馈重排已通过完整核验，采用更优任务时间表'))
        return child
    # New evidence and the pending successor survive; its unfinished clock does
    # not replace any of the parent's accepted playback or command data.
    parent.update(cycle_optimization=dict(before['cycle_optimization'],
        search_status=search_status,assignment_feedback_status=search_status,
        assignment_feedback_successor_run_id=child['run_id']))
    parent['assignment_feedback_geometry_queries_this_call']=child.get('new_geometry_queries',0)
    parent['new_geometry_queries']+=child.get('new_geometry_queries',0)
    save(folder/'result.json',parent)
    progress(dict(stage='cycle_optimization_complete',completed=1,total=1,
        message='任务重排尚未取得更优完整时间表，保留原已验方案与续算记录'))
    return parent


def _processing_feedback_context(station,components):
    """Bind temporal history to original commands, independently of hint search."""
    return dict(schema='processing_feedback_input_context/v1',execution_component_run_id=components['run_id'],
        assignment_id=components['assignment_id'],profile_id=components['profile_id'],scenario_id=components['scenario_id'],
        physical_components_sha256=fingerprint(station.paper_physical_components),
        original_commands_sha256=fingerprint(dict(robot_chains=components['robot_chains'],final_exits=components['final_exits'])))


def _processing_feedback_history(folder,result,context,method_revision):
    """Read production feedback bodies; never infer an absent pending queue."""
    require(result['run_id']==context['execution_component_run_id']and result['assignment_id']==context['assignment_id']
        and result['planning_profile_id']==context['profile_id']and result['scenario_id']==context['scenario_id']
        and fingerprint(result['physical_components'])==context['physical_components_sha256'],'时序历史与本次输入不一致')
    root=(Path(folder)/'reservation_progress_feedback').resolve();indexed={}
    for row in result.get('processing_feedback_attempts',[]):
        p=Path(row['evidence_folder']).resolve()
        if p.is_relative_to(root):indexed[p]=row
    holds={};trials={};sources=[];ledger={};latest=None;pending=None;pending_source=None;loaded=[];arrival_checks={}
    attempts=[p for p in root.glob('attempt_*')if p.is_dir()and re.fullmatch(r'attempt_[0-9]+',p.name)]
    for p in sorted(attempts,key=lambda p:int(p.name.split('_')[-1])):
        if not(p/'feedback_result.json').exists()or not(p/'seed_source.json').exists():continue
        manifest=read(p/'input_context.json')if(p/'input_context.json').exists()else None
        if manifest is not None:
            if manifest['binding']!=context:continue
        elif p not in indexed:continue
        source=read(p/'seed_source.json');feedback=read(p/'feedback_result.json')
        if manifest is not None:
            ledger=deepcopy(feedback.get('actual_parent_side_attempts',{}));latest=p
        revision=manifest['method_revision']if manifest is not None else indexed[p].get('method_revision')
        if manifest is not None and revision==method_revision:
            for row in [*feedback.get('arrival_checks',[]),*(read(path)for path in sorted(p.glob('arrival_*.json')))]:
                arrival_checks[row['parent_clock_sha256'],row['robot_id'],row['task_id']]=deepcopy(row)
        if manifest is not None:pending=None;pending_source=None
        for row in feedback.get('hold_screens',[])if manifest is not None else():
            answer=row['result'].get('witness',{}).get('answer',{})
            if answer.get('status')=='conflict'and answer.get('source')=='original_link_nozzle_geometry'and answer.get('threshold_m')==.007:
                key=fingerprint(row['result']);holds.setdefault(key,dict(deepcopy(row),history_reference=dict(file=str(p/'feedback_result.json'),screen_index=row['candidate_index'])))
        for trial in feedback.get('trials',[]):
            if trial.get('pair_result',{}).get('status')not in('conflict','sampled_pair_clear'):continue
            if manifest is not None:trials[trial['clock_sha256']]=deepcopy(trial)
            if trial['pair_result']['status']=='conflict'and source.get('choice_id'):
                sources.append(dict(deepcopy(source),trial=deepcopy(trial),source='saved_actual_processing_feedback_counterexample'))
        checkpoint=feedback.get('pending_hold_checkpoint')or feedback.get('pending_pair_checkpoint')
        if checkpoint is not None and manifest is not None and revision==method_revision:
            required=('schema','phase','parent','proposal','proposal_timing_signature','profile_id','execution_component_run_id',
                'branch_attempt_counted','branch_attempts','remaining_queue','generated_timing_signatures','last_checked_in_phase')
            require(all(k in checkpoint for k in required),'保存的待查持位缺少完整断点字段')
            pair_phase=checkpoint['schema']=='reserved_processing_pending_pair/v1'
            valid_phase=(checkpoint['phase']in('coarse_rejection_only','complete_six_pair_check')and 'candidate_clock_sha256'in checkpoint
                if pair_phase else checkpoint['schema']=='reserved_processing_pending_hold/v1'and checkpoint['phase']=='held_position_rejection_only')
            require(valid_phase and checkpoint['profile_id']==context['profile_id']and checkpoint['execution_component_run_id']==context['execution_component_run_id']
                and checkpoint['branch_attempts']==ledger,'保存的待查持位与当前账本不一致')
            pending=deepcopy(checkpoint);pending_source=deepcopy(source)
        loaded.append(dict(evidence_folder=str(p),method_revision=revision,has_complete_pending=pending is not None))
    return dict(branch_attempts=ledger,hold_screens=list(holds.values()),previous_trials=list(trials.values()),
        arrival_checks=list(arrival_checks.values()),
        candidate_sources=sources,
        pending_hold_checkpoint=pending if pending is not None and pending['schema']=='reserved_processing_pending_hold/v1'else None,
        pending_pair_checkpoint=pending if pending is not None and pending['schema']=='reserved_processing_pending_pair/v1'else None,
        pending_seed_source=pending_source,
        latest_evidence_folder=str(latest)if latest is not None else None,loaded_attempts=loaded)


def _air_refinement_processing_seeds(folder,context,profile,*,minimum_overlap_s,incumbent_Cmax_s,prefer_shorter_cycle):
    """Hand actual retiming conflicts back to joint-time repair on identical commands."""
    from reservation_progress_feedback import select_processing_feedback_seed
    sources=[]
    for attempt in sorted((Path(folder)/'cycle_optimization/air_refinement').glob('attempt_*')):
        if not(attempt/'input_context.json').exists():continue
        if read(attempt/'input_context.json')['binding']!=context:continue
        components=read(attempt/'execution_components.json')
        command_hash=fingerprint(dict(robot_chains=components['robot_chains'],final_exits=components['final_exits']))
        if command_hash!=context['original_commands_sha256']:continue
        trials=[read(p)for p in sorted(attempt.glob('candidate_*.json'))]
        attempted=[]
        while True:
            seed=select_processing_feedback_seed(components,dict(trials=trials),profile=profile,
                minimum_overlap_s=minimum_overlap_s,incumbent_Cmax_s=incumbent_Cmax_s,
                prefer_shorter_cycle=prefer_shorter_cycle,attempted_choice_ids=attempted)
            if seed is None:break
            attempted.append(seed['choice_id'])
            seed.update(source='saved_actual_air_retiming_counterexample',
                history_reference=dict(evidence_folder=str(attempt),candidate_index=seed['original_candidate_index']))
            sources.append(seed)
    return sources


def _current_processing_feedback_seed(components,profile,source,*,minimum_overlap_s,incumbent_Cmax_s,prefer_shorter_cycle):
    """Use a saved actual failure as a source, not as a restored search queue."""
    from compose_current_execution import compose_execution
    from shared_route_common_time import _state
    trial=source['trial'];targets=source['selected_tasks']
    if trial['pair_result']['status']!='conflict'or(prefer_shorter_cycle and trial['Cmax_s']>=incumbent_Cmax_s-1e-9):return None
    if set(targets)!={r for r,chain in components['robot_chains'].items()if chain}:return None
    for r,t in targets.items():
        op=next((x for x in components['robot_chains'][r]if x['task_id']==t['task_id']),None)
        if op is None or any(op[k]!=t[k]for k in('mode_id','tool_symbol'))or 'seed_process_start_s'not in t:return None
    current=compose_execution(components,[],profile,start_delays_s=trial['start_delays_s'],air_node_waits_s=trial.get('air_node_waits_s',{}),events_only=True)
    witness=trial['pair_result']['witness'];chains=current['command_chains']
    for side in('a','b'):
        nodes=chains[witness['robot_'+side]]['original_clock_nodes'];state=_state(nodes,witness['time_s'],[n['time_s']for n in nodes]);old=witness['state_'+side]
        if state['tool_symbol']!=old['tool_symbol']or max(abs(a-b)for a,b in zip(state['q7'],old['q7']))>1e-10:return None
    starts={r:next(e['time_s']for e in current['original_events']if e['robot_id']==r and e.get('seam_id')==t['task_id']and e['event_code']=='DISPENSE_START')for r,t in targets.items()}
    shifts=[starts[r]-t['seed_process_start_s']for r,t in targets.items()]
    if max(shifts)-min(shifts)>1e-7 or min(starts[r]+t['duration_s']for r,t in targets.items())-max(starts.values())<minimum_overlap_s-1e-9:return None
    critical=max(chains,key=lambda r:chains[r]['completion_time_s']);prefix=witness['time_s']/max(trial['Cmax_s'],1e-9)
    score=([trial['Cmax_s'],trial['start_delays_s'][critical],sum(trial['start_delays_s'].values()),-prefix,trial['candidate_index']]
        if prefer_shorter_cycle else[-prefix,trial['Cmax_s'],-trial['candidate_index']])
    value=deepcopy(source);value.update(ranking_score=score,
        selection_policy='shorter_cycle_saved_actual_counterexample'if prefer_shorter_cycle else'longer_saved_actual_prefix',acceptance_inherited=False)
    return value
