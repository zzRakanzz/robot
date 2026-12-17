"""Play the published common timeline for the current physical station."""
from pathlib import Path
from source_contract import input_backend
from copy import deepcopy
from hashlib import sha256
from uuid import uuid4
import csv,io,json
from route_reuse_components import physical_components,task_references,deferred_tasks

DOMAIN='virtual_tcp_route_simulation'

def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def component_command_fingerprint(components):
    """Exact executable descriptors, excluding run IDs and proof-source metadata."""
    fields=('task_id','robot_id','mode_id','order','tool_symbol','process','incoming_air_path','incoming_bridge_id')
    return fingerprint(dict(robot_chains={robot:[{k:op[k]for k in fields}for op in chain]
        for robot,chain in components['robot_chains'].items()},final_exits=components['final_exits']))

class CurrentVerifiedPlayback:
    def __init__(self,station):
        self.station=station;self.profile=station.scenario.profile
        self.path=(input_backend()/'shared_verified_batches')/'published_current.json'
        self.publication_kinds={}

    def load(self,batch_id=None,*,path=None):
        if path is None and batch_id is not None:
            preferred=getattr(self.station,'verified_clock_paths',{}).get(batch_id)
            if preferred is not None:
                value=self.load(path=preferred)
                if value is not None and value['batch_id']==batch_id:return value
                del value
            for candidate in self.publication_paths():
                if candidate==preferred:continue
                value=self.load(path=candidate)
                if value is not None and value['batch_id']==batch_id:return value
                del value
            return None
        path=path or self.path
        if not path.exists():return None
        version=path.stat().st_mtime_ns
        cache=getattr(self.station,'verified_clock_cache',{})
        cached=cache.get(str(path))
        if cached is not None and cached[0]==version:
            self.publication_kinds[cached[1]['batch_id']]=self.publication_kind(path)
            return cached[1]
        # A full clock can occupy more than a gigabyte once decoded. Keep
        # only the current clock, and index earlier batches by their paths.
        cache.clear()
        del cached
        result=json.loads(path.read_text('utf-8'))
        if result['profile_id']!=self.profile.profile_id:return None
        robots=self.profile.robot_ids;clock=result['clock']
        if (not isinstance(clock.get('robot_ids'),list)or set(clock['robot_ids'])!=set(robots)or
                len(clock['robot_ids'])!=len(robots)or not clock['rows']or
                any(set(row['robots'])!=set(robots)for row in clock['rows'])):return None
        scene=result['scene_binding']
        if not hasattr(self.station,'paper_physical_components'):
            self.station.paper_physical_components=physical_components(self.station.root)
        if self.station.paper_physical_components!=scene['physical_components']:return None
        current_tasks=task_references(self.station.original_source)
        if any(current_tasks.get(t)!=ref for t,ref in scene['source_task_references'].items()):return None
        if not(result['accepted'] and result['joint_verified']):return None
        self.publication_kinds[result['batch_id']]=self.publication_kind(path)
        if not hasattr(self.station,'verified_clock_paths'):self.station.verified_clock_paths={}
        self.station.verified_clock_paths[result['batch_id']]=path
        cache[str(path)]=(version,result);self.station.verified_clock_cache=cache
        return result

    @staticmethod
    def publication_kind(path):
        return ('synchronous_processing_example'if path.name=='published_processing_group_example.json'
                else'verified_common_clock_batch')

    def publication_paths(self):
        # Package-provided demonstration remains independent from new user runs.
        yield self.path
        yield self.path.with_name('published_original709.json')
        yield self.path.with_name('published_processing_group_example.json')
        yield from sorted((self.station.results_dir/'paper_closed_loop').glob('*/publication.json'),reverse=True)

    def summary(self,batch_id=None,*,data=None):
        data=data or self.load(batch_id)
        if data is None:return None
        all_tasks={v['segment_id']for v in self.station.original_source['segments']}
        active=all_tasks-deferred_tasks()
        summary=deepcopy(data['summary'])
        summary.update(scenario_id=self.station.scenario.scenario_id,active_count=len(active),
            pending_count=len(active)-summary['covered_count'],deferred_count=len(all_tasks-active))
        robots=self.profile.robot_ids
        windows=[];count_durations={str(n):0. for n in range(len(robots)+1)}
        for a,b in zip(data['clock']['rows'],data['clock']['rows'][1:]):
            if set(a['robots'])!=set(robots)or set(b['robots'])!=set(robots):
                raise ValueError('Published clock robot scope differs from the current profile')
            count=sum(state['glue_on']and state['phase']=='process'for state in a['robots'].values())
            count_durations[str(count)]+=b['time_s']-a['time_s']
            if count!=len(robots):continue
            seams={r:a['robots'][r].get('seam_id')for r in robots}
            if windows and windows[-1]['end_s']==a['time_s']and windows[-1]['seams']==seams:
                windows[-1]['end_s']=b['time_s'];windows[-1]['duration_s']=b['time_s']-windows[-1]['start_s']
            else:windows.append(dict(start_s=a['time_s'],end_s=b['time_s'],duration_s=b['time_s']-a['time_s'],seams=seams))
        summary.update(execution_robot_ids=list(robots),execution_robot_count=len(robots),
            expected_robot_pair_count=len(robots)*(len(robots)-1)//2,
            playback_scope=self.publication_kinds.get(data['batch_id'],'verified_common_clock_batch'),
            simultaneous_dispensing_count_durations_s=count_durations,
            synchronous_dispensing_windows=windows)
        return summary

    def catalog(self):
        result=[];seen=set()
        for path in self.publication_paths():
            data=self.load(path=path)
            if data is not None and data['batch_id']not in seen:
                result.append(self.summary(data=data));seen.add(data['batch_id'])
            del data
        return result

    def incumbent(self,request,current_modes,*,eligible_task_ids,pending_task_ids):
        """Load a complete feasible input only under the current input contract."""
        data=self.load()
        manifest_path=self.path.parent/'current_incumbent/runtime_manifest.json'
        if data is None or not manifest_path.exists():return None
        manifest=json.loads(manifest_path.read_text('utf-8'))
        if manifest['batch_id']!=data['batch_id']:return None
        if request['planning_profile_id']!=self.profile.profile_id:return None
        contract=manifest['planning_contract']
        if sha256((self.station.root/'station_config.json').read_bytes()).hexdigest()!=contract['station_config_sha256']:return None
        if any(sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=value
                for name,value in contract['backend_files'].items()):return None
        tasks=set(data['summary']['task_ids']);requested=set(request['seam_ids'])
        pending=set(pending_task_ids)
        source_tasks={row['segment_id']for row in self.station.original_source['segments']}
        if(set(eligible_task_ids)!=tasks or not tasks<=requested or
                pending!=requested-tasks or not requested<=source_tasks):return None
        files={}
        for name,row in manifest['files'].items():
            path=(self.path.parent/row['path']).resolve()
            if not path.is_relative_to(self.path.parent.resolve())or not path.is_file():
                raise ValueError('已验可行计划缺少包内证明文件：'+name)
            if path.stat().st_size!=row['bytes']or sha256(path.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('已验可行计划证明文件已变化：'+name)
            files[name]=path
        algorithm=self.path.parent/manifest['algorithm_source']['path']
        if sha256(algorithm.read_bytes()).hexdigest()!=manifest['algorithm_source']['sha256']:
            raise ValueError('已验可行计划算法来源已变化')
        read=lambda name:json.loads(files[name].read_text('utf-8'))
        result=read('result.json');master=read('master.json');components=read('execution_components.json')
        current_constraint=request['constraint'];saved_constraint=result['constraint']
        current_deferred=set(current_constraint['deferred_task_ids'])
        saved_deferred=set(saved_constraint['deferred_task_ids'])
        # The requested task domain may change without changing any accepted motion.
        # Current qualification and pending sets, never old request coverage, bind it.
        if({k:v for k,v in current_constraint.items()if k!='deferred_task_ids'}!=
                {k:v for k,v in saved_constraint.items()if k!='deferred_task_ids'}or
                current_deferred!=deferred_tasks()or requested&current_deferred):return None
        executed={row['task_id']for chain in components['robot_chains'].values()for row in chain}
        if executed!=tasks or executed&current_deferred:return None
        if(request['planning_algorithm_id']!=result['planning_algorithm_id']or
                request['scenario_id']!=result['scenario_id']or
                request.get('settings',{})!=result['settings']):return None
        modes=read('selected_modes.json');by_id={m['mode_id']:m for m in current_modes}
        selected={row['mode_id']for chain in master['robot_chains'].values()for row in chain}
        for mode_id in selected:
            current=by_id.get(mode_id)
            fields=('task_id','robot_id','tool_symbol','process','static_component','source_task_reference')
            if current is None or not any(all(old[k]==current[k]for k in fields)
                    for old in modes if old['mode_id']==mode_id):return None
        execution=read('selected_execution.json');pair=read('pair_result.json');static=read('selected_static_receipt.json')
        from shared_route_common_time import expected_pair_checks
        clock=execution['common_clock'];binding=data['binding']
        controls={k:execution[k]for k in('start_delays_s','air_node_waits_s')}
        if any(k in request and request[k]!=value for k,value in controls.items()):return None
        if(clock!=data['clock']or fingerprint(pair)!=data['pair_result_sha256']or
                fingerprint(static)!=binding['static_result_sha256']or
                components['run_id']!=binding['execution_component_run_id']or
                components['assignment_id']!=binding['allocation_assignment_id']or
                static['execution_component_run_id']!=components['run_id']or static['status']!='complete'or
                not pair['pair_schedule_verified']or pair['selected_clock_sha256']!=clock['clock_sha256']or
                not pair['selected_pair_result']['all_pairs_checked']or
                pair['selected_pair_result']['checked_pairs']!=expected_pair_checks(clock,self.profile.robot_ids)):
            raise ValueError('已验可行计划的静态或完整机对证明绑定不一致')
        profile=self.profile.to_dict();native=execution['native_request']
        sequence={robot:[row['task_id']for row in chain]for robot,chain in master['robot_chains'].items()}
        # robot_chains is the producer's ordered master. Its order is checked
        # independently against the native DISPENSE_START events below.
        for robot,chain in components['robot_chains'].items():
            start=list(self.profile.initial_q7(robot));tool=profile['robots'][robot]['source_initial_tool_symbol']
            nodes=native['assignment']['robot_chains'][robot]['original_clock_nodes'];first=nodes[0]
            if((chain and chain[0]['incoming_air_path']['q7'][0]!=start)or first['q7']!=start or
                    first['tool_symbol']!=tool or first['glue_on']):return None
            if [row['seam_id']for row in nodes if row['event_code']=='DISPENSE_START']!=sequence[robot]:return None
        from paper_cooperative_runtime import execution_components
        from shared_route_common_time import build_common_clock
        rebuilt=execution_components(result,master,current_modes,read('transfer_paths.json'))
        if component_command_fingerprint(rebuilt)!=component_command_fingerprint(components):
            raise ValueError('已验可行计划组件与当前模式及连接不同')
        if build_common_clock(execution['native_request'],self.profile)!=clock:
            raise ValueError('已验可行计划原生时间请求与已验共同钟不同')
        reference=dict(source_batch_id=data['batch_id'],source_run_id=components['run_id'],
            source_assignment_id=components['assignment_id'],source_clock_sha256=clock['clock_sha256'],
            source_command_clock_sha256=clock['command_clock_sha256'],
            source_clock_assignment_id=clock['assignment_id'],
            source_component_commands_sha256=component_command_fingerprint(components),
            source_native_request_sha256=execution['native_request']['request_sha256'],
            source_timing_controls_sha256=fingerprint(controls),source_actual_sequence_sha256=fingerprint(sequence),
            runtime_manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest())
        if current_deferred!=saved_deferred or requested!=set(result['requested_task_ids']):
            reference['constraint_scope_reuse']=dict(kind='task_domain_change_with_identical_execution',
                source_constraint_sha256=fingerprint(saved_constraint),
                current_constraint_sha256=fingerprint(current_constraint),
                source_requested_task_ids=result['requested_task_ids'],
                current_requested_task_ids=sorted(requested),current_pending_task_ids=sorted(pending),
                newly_deferred_task_ids=sorted(current_deferred-saved_deferred),
                reactivated_task_ids=sorted(saved_deferred-current_deferred),
                executed_task_ids_unchanged=True,executed_tasks_exclude_current_deferred=True)
        return dict(publication=data,result=result,master=master,modes=modes,paths=read('transfer_paths.json'),
            components=components,execution=execution,pair=pair,static=static,source_reference=reference,
            proof_dependencies=[dict(name=name,source_path=str(files[name]))for name in manifest.get('proof_dependencies',[])])

    def air_paths(self):
        """Retain gun-off edges from every qualified current-station batch.

        Allocation must keep shortcuts found by previous optimize calls, not
        reconstruct unchanged arms from only the package's original clock.
        load() applies the current scene, task-reference and profile binding;
        a reused edge does not inherit the old multi-robot time proof.
        """
        paths=[]
        seen=set()
        for publication in self.publication_paths():
            data=self.load(path=publication)
            if data is None:continue
            clock_id=data['clock']['clock_sha256']
            if clock_id in seen:continue
            seen.add(clock_id)
            for robot in self.profile.robot_ids:
                nodes=[n for n in data['clock']['original_events']if n['robot_id']==robot]
                run=[];wait_starts={};elapsed_wait=0.
                def flush():
                    if len(run)>1:
                        paths.append(dict(air_path_id=f"retained_common_clock:{clock_id}:{robot}:{len(paths)}",robot_id=robot,
                            tool_symbol=run[0]['tool_symbol'],q7=[n['q7']for n in run],
                            time_s=[n['time_s']-run[0]['time_s']for n in run],glue_on=[False]*len(run),
                            source=dict(batch_id=data['batch_id'],source_clock_sha256=clock_id,
                                first_source_time_s=run[0]['source_time_s'],last_source_time_s=run[-1]['source_time_s'],
                                explicit_schedule_waits_removed=True),
                            static_geometry_path_reused=True,current_connection_verified=False,joint_verified=False))
                    run.clear()
                for original in nodes:
                    n=dict(original)
                    n['source_time_s']=n['time_s']
                    if n.get('event_code')=='WAIT_START':
                        wait_starts[n['owner_id']]=n['time_s']
                    elif n.get('event_code')=='WAIT_END':
                        elapsed_wait+=n['time_s']-wait_starts.pop(n['owner_id'])
                    n['time_s']-=elapsed_wait
                    if n['glue_on'] or n['phase']=='process':flush();continue
                    if run and (run[-1]['tool_symbol']!=n['tool_symbol']or n['time_s']<run[-1]['time_s']):flush()
                    if run and all(run[-1][key]==n[key]for key in('q7','tool_symbol','time_s')):continue
                    run.append(n)
                flush()
        return paths

    def qualified_current_run_ids(self):
        """Name current-scene runtime sources for static-edge/observation reuse."""
        root=self.station.results_dir/'paper_closed_loop'
        return sorted({path.parent.name for path in self.publication_paths()
            if path.parent.parent==root and self.load(path=path)is not None})

    def timing_hints(self,target_execution,*,maximum_hints=4):
        """Project qualified histories onto new commands, then recheck timing.

        A changed assignment can retain useful start times and unique gun-off
        waiting poses. Neither the old time proof nor its acceptance transfers.
        """
        from sdk_timing_seed import project_timing_seed
        root=self.station.results_dir/'paper_closed_loop'
        tasks={n['seam_id']for n in target_execution['common_clock']['original_events']
            if n.get('event_code')=='DISPENSE_START'}
        hints=[];seen=set()
        for path in self.publication_paths():
            if path.parent.parent!=root:continue
            data=self.load(path=path)
            if data is None or set(data['summary']['task_ids'])!=tasks:continue
            clock_id=data['clock']['clock_sha256']
            execution_path=path.with_name('selected_execution.json')
            if clock_id in seen or not execution_path.exists():continue
            execution=json.loads(execution_path.read_text('utf-8'))
            if execution['common_clock']!=data['clock']:continue
            hint=project_timing_seed(execution,target_execution,match_wait_anchors=True)
            hint.update(type='qualified_history_timing_projection',source_run_id=path.parent.name,
                source_Cmax_s=data['clock']['Cmax_s'],inherited_acceptance=False)
            hints.append(hint);seen.add(clock_id)
        hints.sort(key=lambda h:(h['source_Cmax_s'],h['source_clock_sha256']))
        hints=hints[:maximum_hints]
        return dict(start_delay_hints_s=[h['start_delays_s']for h in hints],
            start_air_node_wait_hints_s=[h['air_node_waits_s']for h in hints],
            start_delay_hint_sources=hints)

    def playback(self,batch_id):
        data=self.load(batch_id);summary=self.summary(data=data)if data else None
        if not summary or batch_id!=summary['batch_id']:raise ValueError('该批次不属于当前独立轨道配置')
        from dynamic_playback import model_data
        clock=data['clock'];model,robots=model_data(self.station,{s['tool_symbol']for row in clock['rows']for s in row['robots'].values()})
        pd=self.profile.to_dict()
        if set(robots)!=set(self.profile.robot_ids):raise ValueError('Playback model scope differs from the current profile')
        for rid,robot in robots.items():
            robot['park_tool_symbol']=pd['robots'][rid]['source_initial_tool_symbol']
            robot['station_park_q']=list(self.profile.initial_q7(rid))
        active={s['segment_id']for s in self.station.original_source['segments']}-deferred_tasks()
        scope=dict(schema='verified_shared_common_clock_simulation/v1',enabled=True,execution_domain=DOMAIN,
            batch_id=batch_id,scenario_id=self.station.scenario.scenario_id,profile_id=self.profile.profile_id,
            clock_sha256=clock['clock_sha256'],command_clock_sha256=clock['command_clock_sha256'],
            execution_robot_ids=list(self.profile.robot_ids),playback_scope=summary['playback_scope'],
            verified_seam_ids=summary['task_ids'],active_count=len(active),pending_seam_ids=sorted(active-set(summary['task_ids'])),
            deferred_count=summary['deferred_count'],GLUE_ON_allowed=True,process_trails_allowed=True,task_complete_allowed=True,
            simulation=True,process_qualified=False,process_enforced=False,real_gun_io_observed=False,
            virtual_extension_m=.05,virtual_extension_count=1,source_manifest_sha256=summary['source_manifest_sha256'],
            sampled_joint_verified=True,continuous_time_collision_proof=False,physical_execution_authorized=False,
            pair_audit_sha256=data['pair_result_sha256'],
            physical_scene_scope_sha256=fingerprint(data['scene_binding']),
            geometry_evidence_reused=data['summary']['geometry_evidence_reused'])
        scope['scope_sha256']=fingerprint(scope)
        return dict(**summary,id=summary['run_id'],playback_id=uuid4().hex,start_s=0.,duration_s=clock['Cmax_s'],schema_version=2,
            encoding='verified-common-clock-json',hold_previous=True,common_clock=clock,owner_task_map=data['owners'],
            original_events=clock['original_events'],kinematics=model,robots=robots,trajectories=[],route_simulation=scope,
            process_audit=dict(route_simulation=scope),process_verified=False,real_gun_io_observed=False,
            event_state_source='common_clock_explicit_glue_and_tool')

    def export(self,batch_id):
        data=self.load(batch_id);summary=self.summary(data=data)if data else None
        if not summary or summary['batch_id']!=batch_id:raise ValueError('批次已改变')
        from current_path_export import export_current_paths
        return export_current_paths(self.station,data,summary)


def rail_metric(clock,key):return clock['rail_check'][key]
