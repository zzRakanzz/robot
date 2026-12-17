"""Publish a completed current-clock result for desktop playback and export."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json


def fingerprint(value):
    from hashlib import sha256
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,
                             allow_nan=False).encode()).hexdigest()


def overlap_statistics(clock):
    robots=tuple(sorted(clock['robot_ids']));robot_count=len(robots)
    if (not robots or len(set(robots))!=robot_count or not clock['rows']or
            any(set(row['robots'])!=set(robots)for row in clock['rows'])):
        raise ValueError('Concurrency statistics require the complete explicit clock roster')
    result={'robot_count':robot_count,'robot_ids':list(robots),
        'definition':'commanded seven-axis motion and explicit simulated gun state'}
    for kind in ('moving','glue_on'):
        durations={i:0. for i in range(robot_count+1)}
        per_robot={r:0. for r in robots}
        pair={a+':'+b:0. for a,b in combinations(robots,2)}
        for a,b in zip(clock['rows'],clock['rows'][1:]):
            dt=b['time_s']-a['time_s']
            active={r for r in robots if (a['robots'][r]['q7']!=b['robots'][r]['q7'] if kind=='moving'
                else a['robots'][r]['glue_on'] and a['robots'][r]['phase']=='process')}
            durations[len(active)]+=dt
            for r in active:per_robot[r]+=dt
            for x,y in combinations(sorted(active),2):pair[x+':'+y]+=dt
        result[kind]=dict(duration_by_concurrency_s=durations,per_robot_s=per_robot,pair_overlap_s=pair,
            peak_concurrency=max((i for i,t in durations.items() if t>0),default=0),
            all_robot_s=durations[robot_count],
            at_least_three_s=sum(durations[i]for i in range(3,robot_count+1)),
            at_least_two_s=sum(durations[i]for i in range(2,robot_count+1)),
            exactly_three_s=durations.get(3,0.))
        if robot_count==4:result[kind]['all_four_s']=durations[4]
    return result


def prepare_publication(execution,pair_result,static_result,components,library):
    from shared_route_common_time import expected_pair_checks
    clock=execution['common_clock']
    if pair_result['status']!='pair_schedule_complete' or not pair_result['pair_schedule_verified']:
        raise ValueError('共同时间表尚未完成机器人间净距计算')
    if pair_result['selected_clock_sha256']!=clock['clock_sha256']:
        raise ValueError('共同时间表与机器人间净距结果不属于同一次计算')
    final=pair_result['selected_pair_result']
    if not(final['all_pairs_checked'] and final['checked_pairs']==expected_pair_checks(clock,components['robot_chains'])):
        raise ValueError('共同时间表尚未覆盖当前执行名册的全部机器人对和全部规定采样')
    if static_result['status']!='complete' or static_result['execution_component_run_id']!=components['run_id']:
        raise ValueError('本次实际选用路径的车身和自碰计算尚未完成')
    if sorted(static_result['selected_bridge_path_ids'])!=execution['selected_bridge_path_ids']:
        raise ValueError('共同时间表所选连接与完成静态计算的连接不同')
    if not clock['rail_check']['kinematic_shared_rail_constraints_passed']:
        raise ValueError('路线超出当前独立导轨行程')
    tasks=sorted(op['task_id'] for chain in components['robot_chains'].values() for op in chain)
    mode_lookup={op['task_id']:op for chain in components['robot_chains'].values() for op in chain}
    owners={}
    task_events=defaultdict(list)
    for event in clock['original_events']:
        task=event.get('seam_id')
        owners[event['owner_id']]=dict(robot_id=event['robot_id'],task_id=task)
        if task:task_events[task].append(event)
    jobs=[]
    for task in tasks:
        events=task_events[task];mode=mode_lookup[task]
        jobs.append(dict(seam_id=task,robot_id=mode['robot_id'],mode_id=mode['mode_id'],order=mode['order'],
            start_s=min(e['time_s'] for e in events),end_s=max(e['time_s'] for e in events),
            process_start_s=next(e['time_s'] for e in events if e['event_code']=='DISPENSE_START'),
            process_end_s=next(e['time_s'] for e in events if e['event_code']=='DISPENSE_END'),status='certified'))
    binding=dict(profile_id=clock['profile_id'],source_clock_sha256=clock['clock_sha256'],
        clock_sha256=clock['clock_sha256'],execution_component_run_id=components['run_id'],
        allocation_assignment_id=components['assignment_id'],
        static_result_sha256=fingerprint(static_result),pair_result_sha256=fingerprint(pair_result))
    batch=fingerprint(binding)
    for job in jobs:job['candidate_id']=batch[:32]
    scene=dict(physical_components=library['physical_components'],
        source_task_references={t:library['source_task_references'][t] for t in tasks})
    summary=dict(action='shared_verified_plan',shared_verified_batch=True,batch_id=batch,
        run_id=fingerprint(dict(batch=batch,purpose='playback'))[:32],allocation_run_id=components['run_id'],
        profile_id=clock['profile_id'],source_profile_id=clock['profile_id'],
        research_assignment_id=clock['assignment_id'],allocation_assignment_id=components['assignment_id'],
        assignment_algorithm_id='paper_closed_loop_shared',
        clock_sha256=clock['clock_sha256'],command_clock_sha256=clock['command_clock_sha256'],
        source_manifest_sha256=fingerprint(binding),execution_domain='virtual_tcp_route_simulation',
        replay_ready=True,task_ids=tasks,covered_count=len(tasks),active_robot_ids=sorted(r for r,c in components['robot_chains'].items()if c),
        inactive_robot_ids=sorted(r for r,c in components['robot_chains'].items()if not c),assignments=jobs,makespan_s=clock['Cmax_s'],
        minimum_interrobot_mm=final['minimum_lower_bound_m']*1000,minimum_is_capped_lower_bound=True,
        sampled_joint_verified=True,continuous_time_collision_proof=False,physical_execution_authorized=False,
        rail_moving_time_s=clock['rail_check']['total_rail_moving_time_s'],
        total_rail_distance_m=clock['rail_check']['total_rail_distance_m'],motion_overlap=overlap_statistics(clock),
        clock_node_count=len(clock['rows']),original_event_count=len(clock['original_events']),
        geometry_evidence_reused=True,reuse_scope='unchanged processing and air paths; changed links and current timing computed',
        fresh_geometry_queries=pair_result['geometry_queries'])
    return dict(schema='published_current_execution/v1',batch_id=batch,profile_id=clock['profile_id'],
        accepted=True,joint_verified=True,clock=clock,owners=owners,summary=summary,binding=binding,
        scene_binding=scene,pair_result_sha256=binding['pair_result_sha256'])


def main():
    p=argparse.ArgumentParser()
    for name in ('execution','pair-result','static-result','components','library','destination'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();read=lambda path:json.loads(path.read_text('utf-8-sig'))
    publication=prepare_publication(read(args.execution),read(args.pair_result),read(args.static_result),
        read(args.components),read(args.library))
    args.destination.parent.mkdir(parents=True,exist_ok=True)
    temp=args.destination.with_suffix('.tmp')
    temp.write_text(json.dumps(publication,ensure_ascii=False,separators=(',',':'),allow_nan=False),'utf-8')
    temp.replace(args.destination)
    print(json.dumps(dict(batch_id=publication['batch_id'],tasks=publication['summary']['covered_count'],
        Cmax_s=publication['summary']['makespan_s'],destination=str(args.destination)),ensure_ascii=False))


if __name__=='__main__':main()
