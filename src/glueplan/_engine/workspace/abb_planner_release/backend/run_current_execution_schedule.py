"""Calculate original-geometry interference and local timing for current routes."""
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    for key in ('runtime','components','bridges','profile','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--cpu-slot',type=int,required=True)
    parser.add_argument('--max-candidates',type=int,default=128)
    parser.add_argument('--minimum-all-robot-processing-overlap-s',type=float,default=0.)
    parser.add_argument('--coordination-method',choices=('local_air_node_coordination','prioritized_reservations'),
        default='local_air_node_coordination')
    parser.add_argument('--reservation-order',nargs='+')
    parser.add_argument('--reservation-hint-index',type=int)
    parser.add_argument('--reuse-pair-output',type=Path,action='append',default=[])
    parser.add_argument('--incumbent-pair-output',type=Path)
    parser.add_argument('--timing-seed-pair-output',type=Path)
    parser.add_argument('--repair-candidate',type=Path)
    args = parser.parse_args()
    if args.incumbent_pair_output and args.timing_seed_pair_output:
        parser.error('Choose a same-run incumbent or a cross-run numerical seed, not both')
    if args.timing_seed_pair_output and args.coordination_method!='prioritized_reservations':
        parser.error('Cross-run numerical timing seeds require prioritized_reservations')
    runtime = args.runtime
    mirror = runtime/'mirror_v001'
    for path in (runtime/'python_deps',mirror/'publication_workbench/20261121/conference_paper/code',
                 mirror/'publication_workbench/20261120/closed_loop_planning/code',
                 runtime/'registered_runtime_cost_aware_feedback_weights_v001/code',
                 runtime/'paper_cpu_torch',Path(__file__).parent):
        sys.path.insert(0,str(path))
    from cpu_geometry_slots import CpuSlotLocks
    from general_development_runner import source_builder
    from shared_rail_station_profile import SharedRailStationProfile
    from schedule_current_execution import CurrentPairGeometry,schedule_execution,schedule_prioritized_reservations
    read = lambda path:json.loads(path.read_text('utf-8-sig'))
    def pair_context(folder):
        path=folder/'result.json'
        return read(path if path.exists() else folder/'best_so_far_result.json')
    components,bridges = read(args.components),read(args.bridges)['records']
    profile_data = read(args.profile)
    profile_id = profile_data.pop('profile_id')
    profile = object.__new__(SharedRailStationProfile)
    object.__setattr__(profile,'_payload',json.dumps(profile_data,ensure_ascii=True,separators=(',',':')).encode('ascii'))
    object.__setattr__(profile,'profile_id',profile_id)
    args.output.mkdir(parents=True,exist_ok=False)
    def write(name,data):
        temp = args.output/(name+'.tmp')
        temp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
        temp.replace(args.output/name)
    started = perf_counter()
    def event(stage,**values):
        print(json.dumps(dict(stage=stage,pid=os.getpid(),elapsed_s=perf_counter()-started,**values)),flush=True)
    with CpuSlotLocks(runtime,args.cpu_slot):
        workspace = mirror/'outputs/最终整合版_20261120/desktop/package-resources/workspace'
        builder = source_builder(workspace,runtime/'overlay_server_cache_v001/exact_subset_body_adapter.py',
            started,24*3600.,event=event,profile='body9',maximum_body_cache_triangles=6000000)
        robot = next(iter(components['robot_chains']))
        tool = profile.to_dict()['robots'][robot]['source_initial_tool_symbol']
        source = builder(robot,tool)
        oracle = CurrentPairGeometry(source,profile)
        incumbent = None
        timing_seed = None
        repair_seed = None
        if args.incumbent_pair_output:
            previous=read(args.incumbent_pair_output/'result.json')
            if (previous['profile_id']!=profile.profile_id or previous['source_scene']!=source.context.scene_hash
                    or previous['run_id']!=components['run_id']):
                raise ValueError('Incumbent belongs to a different station or task-chain selection')
            incumbent=dict(execution=read(args.incumbent_pair_output/previous['selected_execution_ref']),
                           pair_result=previous)
        if args.timing_seed_pair_output:
            previous=read(args.timing_seed_pair_output/'result.json')
            if previous['profile_id']!=profile.profile_id or previous['source_scene']!=source.context.scene_hash:
                raise ValueError('Numerical timing seed belongs to a different physical station')
            old=read(args.timing_seed_pair_output/previous['selected_execution_ref'])
            pair=previous['selected_pair_result'];clock=old['common_clock']
            if not(previous['pair_schedule_verified']and pair['all_pairs_checked']and
                pair['checked_pairs']==6*len(clock['rows'])and previous['selected_clock_sha256']==clock['clock_sha256']):
                raise ValueError('Numerical timing seed must identify a real complete prior clock')
            timing_seed=dict(profile_id=profile.profile_id,source_run_id=previous['run_id'],
                source_clock_sha256=clock['clock_sha256'],start_delays_s=old.get('start_delays_s',{}),
                air_node_waits_s=old.get('air_node_waits_s',{}),acceptance_inherited=False)
        if args.repair_candidate:
            previous=pair_context(args.repair_candidate.parent)
            if (previous['profile_id']!=profile.profile_id or previous['source_scene']!=source.context.scene_hash
                    or previous['run_id']!=components['run_id']):
                raise ValueError('Repair candidate belongs to a different station or task-chain selection')
            trial=read(args.repair_candidate)
            provenance=trial.get('repair_source') or {}
            root=provenance.get('root_candidate_index')
            hint_index=provenance.get('start_delay_hint_index')
            if hint_index is None and root is not None:
                hint_index=(previous['trials'][root].get('repair_source') or {}).get('start_delay_hint_index')
            repair_seed=dict(start_delays_s=trial['start_delays_s'],
                air_node_waits_s=trial.get('air_node_waits_s',{}),start_delay_hint_index=hint_index,
                source_candidate=str(args.repair_candidate.resolve()))
        for observation_output in args.reuse_pair_output:
            previous=pair_context(observation_output)
            if previous['profile_id']!=profile.profile_id or previous['source_scene']!=source.context.scene_hash:
                raise ValueError('Pair observations belong to a different physical station')
            with (observation_output/'pair_observations.jsonl').open(encoding='utf-8') as old:
                for line in old:oracle.retain_observation(json.loads(line))
            event('retained_pair_observations',unique_states=len(oracle.results))
        with (args.output/'pair_observations.jsonl').open('w',encoding='utf-8') as stream:
            count,last = 0,perf_counter()
            def record(row):
                nonlocal count,last
                if not row['answer'].get('reused_identical_geometry',False):
                    stream.write(json.dumps(row,separators=(',',':'))+'\n')
                count += 1
                if perf_counter()-last>=15.:
                    stream.flush()
                    event('pair_progress',checked=count,fresh_queries=oracle.queries,reused=oracle.reused)
                    last = perf_counter()
            def candidate(trial,proposal):
                write('candidate_%03d.json'%trial['candidate_index'],trial)
                if trial.get('first_feasible'):
                    write('first_feasible_execution.json',proposal)
                if trial.get('improves_incumbent'):
                    stream.flush()
                    write('best_so_far_execution.json',proposal)
                    write('best_so_far_result.json',dict(status='pair_schedule_complete',
                        selected_candidate_index=trial['candidate_index'],selected_pair_result=trial['pair_result'],
                        selected_clock_sha256=trial['clock_sha256'],pair_schedule_verified=True,
                        geometry_queries=oracle.queries,reused_pair_queries=oracle.reused,
                        source_scene=source.context.scene_hash,profile_id=profile.profile_id,
                        run_id=components['run_id'],selected_execution_ref='best_so_far_execution.json',
                        optimization_continues=True,accepted=False,joint_verified=False,
                        static_sampling_completion_required=True,wall_s=perf_counter()-started,
                        pair_observation_storage='new_geometry_queries_only',
                        retained_observation_outputs=[str(p.resolve()) for p in args.reuse_pair_output]))
                event('candidate_complete',candidate_index=trial['candidate_index'],
                    status=trial['pair_result']['status'],Cmax_s=trial['Cmax_s'])
            if args.coordination_method=='prioritized_reservations':
                if repair_seed is not None:
                    raise ValueError('Reservation mode takes explicit order and timing hints, not a local conflict candidate')
                start=None
                if args.reservation_hint_index is not None:
                    start=components['start_delay_hints_s'][args.reservation_hint_index]
                result=schedule_prioritized_reservations(components,bridges,profile,oracle,
                    priority_order=args.reservation_order,max_candidates=args.max_candidates,
                    on_record=record,on_candidate=candidate,start_delays_s=start,timing_incumbent=incumbent,
                    timing_seed=timing_seed,
                    minimum_all_robot_processing_overlap_s=args.minimum_all_robot_processing_overlap_s)
            else:
                result = schedule_execution(components,bridges,profile,oracle,max_candidates=args.max_candidates,
                    on_record=record,on_candidate=candidate,incumbent=incumbent,repair_seed=repair_seed,
                    minimum_all_robot_processing_overlap_s=args.minimum_all_robot_processing_overlap_s)
        if result.get('selected_execution'):
            write('selected_execution.json',result.pop('selected_execution'))
            result['selected_execution_ref'] = 'selected_execution.json'
        if result.get('first_feasible_execution'):
            write('first_feasible_execution.json',result.pop('first_feasible_execution'))
            result['first_feasible_execution_ref']='first_feasible_execution.json'
        result.update(wall_s=perf_counter()-started,source_scene=source.context.scene_hash,
            profile_id=profile.profile_id,run_id=components['run_id'],
            pair_observation_storage='new_geometry_queries_only',
            retained_observation_outputs=[str(p.resolve()) for p in args.reuse_pair_output])
        write('result.json',result)
        event('completed',status=result['status'],fresh_queries=oracle.queries,reused=oracle.reused)


if __name__=='__main__':
    main()
