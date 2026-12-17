"""Bind the offline, CAD-verified closed-door clocks to desktop allocation and replay runs."""
import csv
import gzip
import hashlib
import json
import math
import re
from io import StringIO
from itertools import combinations
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dynamic_playback import encode_playback, model_data
from cross_side_scheduler import choose_schedule, clash_key

PLANNER = 'cross_side_reachability'
from rail_profiles import RAIL_BOUNDS
PROFILES = tuple(RAIL_BOUNDS)
MULTI_ENTRY = 'multi_entry_balanced'
VARIANTS = ('same_side', 'reservation', 'cross_side', 'rail_aware', 'four_glue','rail_augmented','productive','four_glue_efficient','four_glue_two_wave','symmetry_balance',MULTI_ENTRY)
SYNC_VARIANTS = ('four_glue','four_glue_efficient','four_glue_two_wave','symmetry_balance')
DERIVED_VARIANTS = (*SYNC_VARIANTS,'rail_augmented','productive')
ROBOTS = ('R11', 'R12', 'R21', 'R22')
DEFERRED = {'G_R12_007', 'G_R12_008', 'G_R22_019'}
DATA = Path(__file__).with_name('cross_side_data')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_file(root, name, expected):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or sha(path) != expected:
        raise ValueError('交付数据缺失或摘要不一致，请重新解压完整交付包。')
    return path


def published_multi_entry(root, profile, entry):
    """Expose the new selector only for its own verified, indexed release."""
    if profile != 'layout_3200' or not isinstance(entry,dict):
        return False
    try:
        result=load(checked_file(root,entry['result'],entry['result_sha256']))
        return (result.get('passed') is True and result.get('variant')==MULTI_ENTRY
                and result.get('profile')==profile and result.get('search_status')=='all_placed'
                and bool(result.get('seams')) and result.get('commands_sha256')==entry['commands_sha256']
                and (root/entry['commands']).is_file() and bool(result.get('schedule_problem_sha256')))
    except (KeyError,ValueError,OSError,TypeError):
        return False


def verify_multi_entry_rebuild(data,result,commands,owners,source):
    """Bind the actual MILP package placements to every new operation and phase."""
    if (data.get('variant')!=MULTI_ENTRY or data.get('profile')!=result['profile']
            or result.get('variant')!=MULTI_ENTRY or data.get('search_status')!='all_placed'
            or result.get('search_status')!='all_placed' or data.get('source_profile')!='field_3200'
            or data.get('source_variant')!='rail_aware' or
            any(not re.fullmatch('[0-9a-f]{64}',str(data.get(k,''))) for k in ('allocation_sha256','catalog_sha256'))):
        raise ValueError('多入口策略缺少对应的分配证据、轨道工况或完整排程。')
    original={r['seam_id'] for r in source['assignments']}
    replaced=data.get('replaced_members',[])
    if set(replaced)!=original or len(replaced)!=len(original):
        raise ValueError('新策略没有完整标记基准任务的替换范围。')
    starts=data.get('segment_start_s',{})
    rows=commands['assignments']
    ids={r['candidate_id'] for r in rows}
    if (ids!=set(starts) or len(ids)!=len(rows)
            or any(not math.isfinite(starts[r['candidate_id']]) or abs(starts[r['candidate_id']]-r['start_s'])>1e-7 for r in rows)):
        raise ValueError('新策略的七轴指令与共同时间轴不一致。')
    placements=data.get('placements',{})
    selected=data.get('selected_package_ids',[])
    if not placements or set(placements)!=set(selected) or len(placements)!=len(selected):
        raise ValueError('新策略的闭环运动包清单与排程不一致。')
    by_task={}
    for pid,p in placements.items():
        start,end=p['start_s'],p['end_s']
        if (not math.isfinite(start) or not math.isfinite(end) or start < -1e-8 or end<=start
                or p['robot_id'] not in ROBOTS or not p['seam_ids']):
            raise ValueError('运动包的执行臂或时间边界无效。')
        for sid in p['seam_ids']:
            if sid in by_task or owners.get(sid)!=p['robot_id']:
                raise ValueError('同一胶路重复分配，或实际执行臂与运动包不一致。')
            by_task[sid]=p
    if set(by_task)!=set(owners):
        raise ValueError('运动包遗漏实际执行的胶路。')
    for row in rows:
        pkg=by_task[row['seam_id']]
        if row['start_s']<pkg['start_s']-1e-7 or row['end_s']>pkg['end_s']+1e-7:
            raise ValueError('指令超出选定运动包的加工时段。')
    found=set()
    for job in data.get('new_jobs',[]):
        sid=job['seam'];p=result['per_seam'].get(sid,{})
        begin,end=job['begin'],job['end']
        if (sid in found or sid not in by_task or job['robot']!=owners[sid] or job['port']!=p['tool_symbol']
                or not math.isfinite(begin) or not math.isfinite(end) or begin< -1e-8 or end<=begin
                or abs(begin-p['starts_at_s'])>1e-7 or abs(end-p['ends_at_s'])>1e-7):
            raise ValueError('完整重建的胶路、喷口或时间与实际指令不符。')
        found.add(sid)
    if found!=set(owners):
        raise ValueError('新策略的加工任务清单不完整。')


def verify_package_commands(data, result, commands, allocation, catalog, book):
    """Replay package selection and local-to-global shifts using portable, hash-bound inputs."""
    plan=allocation.get('solver_result',allocation)
    picked=plan.get('selected_packages',[])
    pids=[p['package_id'] for p in picked]
    catalogue={p['package_id']:p for p in catalog['packages']}
    if (len(catalogue)!=len(catalog['packages']) or len(set(pids))!=len(pids) or set(pids)!=set(data['selected_package_ids'])
            or catalog['profile']!=result['profile'] or catalog['parks']!=result['parks'] or catalog['rail_bounds_m']!=result['rail_bounds_m']
            or plan.get('coverage')!=len(result['seams']) or set(plan.get('per_seam',{}))!=set(result['seams'])):
        raise ValueError('分配、候选包和已核验命令不属于同一工况或任务集。')
    expected={r:[] for r in ROBOTS}
    actual={r:[] for r in ROBOTS}
    for pick in picked:
        pid=pick['package_id'];pkg=catalogue.get(pid);slot=data['placements'][pid]
        if (not pkg or pkg.get('verified') is not True or pkg['robot_id']!=pick['robot_id'] or pkg['seam_ids']!=pick['seam_ids']
                or slot['robot_id']!=pkg['robot_id'] or set(slot['seam_ids'])!=set(pkg['seam_ids'])
                or abs(slot['end_s']-slot['start_s']-pkg['duration_s'])>1e-7 or pid not in book):
            raise ValueError('选择的闭环运动包与排程来源不一致。')
        if any(plan['per_seam'][s]['robot_id']!=pkg['robot_id'] or plan['per_seam'][s]['package_id']!=pid for s in pkg['seam_ids']):
            raise ValueError('分配器输出与胶路归属不一致。')
        for sid in pkg['seam_ids']:
            certified=book[pid]['per_seam'][sid]
            observed=result['per_seam'][sid]
            shift=slot['start_s']
            if (certified['tool_symbol']!=observed['tool_symbol']
                    or any(abs(shift+certified[field]-observed[field])>1e-7 for field in ('starts_at_s','ends_at_s'))):
                raise ValueError('胶路工艺时间或喷口与闭环证据不符。')
            for win in certified['window_reservations']:
                if not any(hit['window']==win['window'] and hit['enter_s']<=shift+win['enter_s']+1e-7
                           and hit['release_s']>=shift+win['release_s']-1e-7 for hit in observed['window_reservations']):
                    raise ValueError('共同时间表未保留闭环包要求的入口独占区间。')
        local=book[pid]['commands']
        for j in local['assignments']:
            expected[j['robot_id']].append((j['start_s']+slot['start_s'],j['end_s']+slot['start_s'],
                                            j['seam_id'],local['routes'][j['candidate_id']]))
    for j in commands['assignments']:
        actual[j['robot_id']].append((j['start_s'],j['end_s'],j['seam_id'],commands['routes'][j['candidate_id']]))
    for rid in ROBOTS:
        left=sorted(expected[rid], key=lambda r:r[0])
        right=sorted(actual[rid], key=lambda r:r[0])
        if len(left)!=len(right) or any(abs(a[0]-b[0])>1e-7 or abs(a[1]-b[1])>1e-7 or a[2:]!=b[2:] for a,b in zip(left,right)):
            raise ValueError('共同时间轴的实际工艺、时间或七轴轨迹已偏离已选闭环包。')


def allocation_objectives(catalog, plan):
    """Evaluate the actual selected motions at all four levels of the signed policy."""
    from multi_entry_allocator import MIRROR
    expected_order=['coverage','mirror','bottleneck_workload','regularization']
    stages=plan['solver_stages']
    def close(a,b):
        return math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-9)
    if (not plan.get('lexicographic_optimality_proven') or plan.get('objective_order')!=expected_order
            or [s['stage'] for s in stages]!=expected_order or any(s.get('status')!='optimal' or s.get('solver_code')!=0
            or not close(s['retained_objective'],s['mip_dual_bound']) for s in stages)):
        raise ValueError('多入口求解未证明全部层级最优，无法沿用已有几何时间表。')
    pids=[p['package_id'] for p in plan['selected_packages']]
    packages={p['package_id']:p for p in catalog['packages']}
    active=set(catalog['active_ids'])-set(catalog.get('deferred_ids',[]))
    if len(set(pids))!=len(pids) or not set(pids)<=packages.keys():
        raise ValueError('多入口求解结果含未知或重复的运动包。')
    owners={};loads=dict.fromkeys(ROBOTS,0.);air=0.
    for pid in pids:
        p=packages[pid];r=p['robot_id']
        if p.get('verified') is not True or not p.get('proof_refs') or not set(p['seam_ids'])<=active:
            raise ValueError('多入口求解选中了未核验或非活动胶路。')
        loads[r]+=p['duration_s'];air+=p['air_s']
        for s in p['seam_ids']:
            if s in owners or plan['per_seam'].get(s)!={'robot_id':r,'package_id':pid}:
                raise ValueError('已选运动包中的胶路重复或归属不一致。')
            owners[s]=r
    weights=plan['weights'];preferences=catalog.get('preferred_robots',{})
    mirror=sum(a in owners and b in owners and MIRROR[owners[a]]!=owners[b] for a,b in catalog['mirror_pairs'])
    outside=sum(bool(preferences.get(s)) and r not in preferences[s] for s,r in owners.items())
    regularizer=mirror*weights['mirror_penalty_s']+outside*weights['zone_penalty_s']+air*weights['air_weight']
    optimum=plan['min_maximum_service_load_s'];peak=max(loads.values())
    actual=[-len(owners),mirror,optimum,regularizer]
    if (set(plan['per_seam'])!=set(owners) or plan['coverage']!=len(owners) or not close(peak,plan['service_bottleneck_s'])
            or peak < optimum-1e-6 or peak > optimum+plan['makespan_slack_s']+1e-6
            or any(not close(value,stage['retained_objective']) for value,stage in zip(actual,stages))):
        raise ValueError('所选运动包复算的覆盖、镜像、工时或空程目标与最优证明不一致。')
    return dict(zip(expected_order,actual))


def live_multi_entry(catalog,signed):
    from multi_entry_allocator import allocate
    if signed.get('prioritize_mirror') is not True:
        raise ValueError('该多入口工况没有镜像优先的已签发分配策略。')
    weights=signed['weights']
    began=perf_counter()
    fresh=allocate(catalog,prioritize_mirror=True,makespan_slack_s=signed['makespan_slack_s'],
                   mirror_penalty_s=weights['mirror_penalty_s'],zone_penalty_s=weights['zone_penalty_s'],
                   air_weight=weights['air_weight'])
    wall=perf_counter()-began
    if (fresh['canonical_catalog_sha256']!=signed.get('canonical_catalog_sha256')
            or fresh['input_commands_sha256']!=signed.get('input_commands_sha256')
            or fresh['input_commands_sha256']!=catalog['commands_sha256']):
        raise ValueError('在线分配使用的候选数据与发布版本不一致。')
    current=allocation_objectives(catalog,fresh);previous=allocation_objectives(catalog,signed)
    if any(not math.isclose(current[k],previous[k],rel_tol=1e-9,abs_tol=1e-5) for k in current):
        raise ValueError('在线最优目标已变化，需重新核验所选运动包的共同时间表。')
    live_ids=sorted(p['package_id'] for p in fresh['selected_packages'])
    signed_ids=sorted(p['package_id'] for p in signed['selected_packages'])
    basis='identical_selected_packages' if live_ids==signed_ids else 'equivalent_optimal_signed_representative'
    return dict(dispatch_method='live_multi_entry_milp_with_signed_geometry',live_milp_solver_s=wall,live_milp_optimal=True,
                live_milp_objective_values=current,live_milp_stage_proofs=fresh['solver_stages'],
                live_selected_package_ids=live_ids,executed_package_ids=signed_ids,geometry_reuse_basis=basis,
                fresh_geometry_evaluation=False)


def run_file(station, value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{32}', value):
        raise ValueError('无效的规划批次编号。')
    return station.results_dir / 'runs' / (value + '.json')


def same_pose(a, b):
    return len(a) == len(b) == 7 and all(abs(x-y) < 1e-7 for x,y in zip(a,b))


def validate_clock(commands, result, bounds, profile, meta):
    if not result.get('passed') or set(bounds) != set(ROBOTS) or set(result['parks']) != set(ROBOTS):
        raise ValueError('缺少四机工况或核验依据。')
    from window_reservations import conflicts
    if conflicts(result['per_seam']):
        raise ValueError('共同时间表含不同机械臂对同一车窗的重叠占用。')
    pairs = result['minimum_pair_m']
    if (len(pairs) != 6 or any(not math.isfinite(v) or v < .007-1e-10 for v in pairs.values())
            or not 0 < result['sample_period_s'] <= .05000001 or result['time_count'] < 2
            or result['pair_samples'] != 6*result['time_count']):
        raise ValueError('四机净距或复核采样未满足该工况。')
    prev = {}; ends = dict.fromkeys(ROBOTS, 0.); glue = {}; phases = []
    for rid in ROBOTS:
        lo,hi = bounds[rid]
        if not all(map(math.isfinite,(lo,hi))) or hi<=lo or (profile!='extended' and abs(hi-lo-3.2)>1e-7):
            raise ValueError('固定导轨区间与工况不匹配。')
        parked = result['parks'][rid]
        prev[rid] = parked['q'] if isinstance(parked,dict) else parked
        if not same_pose(prev[rid],prev[rid]) or not lo-1e-8 <= prev[rid][0] <= hi+1e-8:
            raise ValueError('初始待机位越界。')
    for row in sorted(commands['assignments'],key=lambda x:(x['start_s'],x['robot_id'])):
        rid=row['robot_id']; sid=row['seam_id']; cid=row['candidate_id']
        route=commands['routes'][cid]; t=row['start_s']
        if not math.isfinite(t) or t < ends[rid]-1e-7:
            raise ValueError('同一机械臂存在重叠指令。')
        lo,hi=bounds[rid]
        for phase,b in route['phases'].items():
            q=b['q']; ts=b['t_s']
            if (not q or len(q)!=len(ts) or abs(ts[0])>1e-8 or not all(map(math.isfinite,ts))
                    or any(s1<=s0 for s0,s1 in zip(ts,ts[1:])) or not same_pose(prev[rid],q[0])
                    or any(len(x)!=7 or not all(map(math.isfinite,x)) or not lo-1e-8<=x[0]<=hi+1e-8 for x in q)):
                raise ValueError(f'{rid} 的 {sid} 出现轨迹不连续、时间无效或导轨越界。')
            if phase=='dispense':
                if sid not in meta['seams'] or sid in DEFERRED or sid in glue or not route.get('tool_symbol'):
                    raise ValueError('开胶任务重复或与源工艺不匹配。')
                glue[sid]=rid
            phases.append((rid,sid,cid,route.get('tool_symbol'),phase,t,b))
            t+=ts[-1]; prev[rid]=q[-1]
        if abs(row['end_s']-t)>1e-6:
            raise ValueError('指令和调度时长不一致。')
        ends[rid]=t
    if (set(glue)!=set(result['seams']) or len(glue)!=len(result['seams'])
            or any(set(result['seams_by_robot'][r])!={s for s,v in glue.items() if v==r} for r in ROBOTS)
            or abs(max(ends.values())-result['duration_s'])>1e-6):
        raise ValueError('开胶区间与已验任务清单不一致。')
    for rid in ROBOTS:
        park=result['parks'][rid]
        if not same_pose(prev[rid],park['q'] if isinstance(park,dict) else park):
            raise ValueError('加工结束时有机械臂未回到本批次待机位。')
    return glue,phases


def csv_data(headers, rows):
    stream=StringIO(newline=''); w=csv.writer(stream);w.writerow(headers);w.writerows(rows)
    return '\ufeff'+stream.getvalue()


def rail_metrics(phases, parks):
    """Charge a closed-gun move to the next operation, and keep the final return separate."""
    robots = {}
    seams = {}
    for rid in ROBOTS:
        parked = parks[rid]
        home = (parked['q'] if isinstance(parked, dict) else parked)[0]
        air = dispensing = transfer = peak = 0.0
        low = high = last = home
        for robot, sid, _, _, phase, _, block in phases:
            if rid != robot:
                continue
            positions = [sample[0] for sample in block['q']]
            steps = [abs(b-a) for a,b in zip(positions,positions[1:])]
            times = block['t_s']
            peak = max([peak] + [dx/(b-a) for dx,a,b in zip(steps,times,times[1:])])
            distance = sum(steps)
            low = min(low, min(positions))
            high = max(high, max(positions))
            last = positions[-1]
            if phase == 'dispense':
                seams[sid] = dict(rail_entry_m=positions[0], rail_exit_m=last,
                                  rail_transfer_m=transfer, rail_during_glue_m=distance)
                transfer = 0.
                dispensing += distance
            else:
                transfer += distance
                air += distance
        robots[rid] = dict(travel_m=air+dispensing, air_m=air, dispensing_m=dispensing,
                           return_after_last_m=transfer, range_m=[low,high],
                           initial_e1_m=home, terminal_e1_m=last, max_speed_m_s=peak)
    return robots, seams


def workload_metrics(phases):
    """Measure planned phase time and idle time from the actual common clock."""
    rows = {}
    for rid in ROBOTS:
        selected = [(phase, start, block) for robot, _, _, _, phase, start, block in phases if robot == rid]
        finish = max((start + block['t_s'][-1] for _, start, block in selected), default=0.)
        glue = sum(block['t_s'][-1] for phase, _, block in selected if phase == 'dispense')
        commanded = sum(block['t_s'][-1] for _, _, block in selected)
        rows[rid] = dict(dispense_s=glue, air_phase_s=commanded-glue,
                         waiting_s=max(0., finish-commanded), finish_s=finish,
                         seams=len({seam for robot, seam, _, _, phase, _, _ in phases if robot == rid and phase == 'dispense'}))
    return rows


class CrossSideBatch:
    def __init__(self, station, request, save, data_root=DATA):
        self.st=station; self.save=save; self.req=request; self.root=data_root
        self.profile=request.get('rail_profile'); self.variant=request.get('comparison_variant','cross_side')
        if (station.process_reference!='source_command' or self.profile not in PROFILES or self.variant not in VARIANTS
                or request.get('planning_algorithm_id')!=PLANNER):
            raise ValueError('请选择原 RAPID 工艺、有效导轨工况和跨侧规划方法。')
        index=load(data_root/'index.json'); p=index['profiles'][self.profile]; v=p['variants'].get(self.variant)
        if not v or not v.get('commands') or not v.get('result'):
            raise ValueError('该对照尚无已核验四机时间表。')
        if self.variant==MULTI_ENTRY and not published_multi_entry(data_root,self.profile,v):
            raise ValueError('多入口策略尚无对应工况的已核验时间表。')
        m=data_root/'metadata.json'; self.meta=load(m)
        if index.get('metadata_sha256') and sha(m)!=index['metadata_sha256']:
            raise ValueError('场景胶路索引摘要不一致。')
        self.source_sha=sha(station.root/'source/source_station.json')
        if (self.meta['source_sha256']!=self.source_sha or index['pose_fingerprint']!=station.pose_fingerprint
                or self.meta.get('simulation_contract_sha256',station.simulation_contract_sha256)!=station.simulation_contract_sha256):
            raise ValueError('轨迹对应另一版本的源胶路。')
        self.result_path=checked_file(data_root,v['result'],v['result_sha256'])
        self.command_path=checked_file(data_root,v['commands'],v['commands_sha256'])
        self.result=load(self.result_path);self.commands=load(self.command_path);self.bounds=p['rail_bounds_m']
        if self.result['commands_sha256']!=v['commands_sha256']:
            raise ValueError('共同时间表缺少对应的七轴指令依据。')
        self.id_hash=v['commands_sha256'];self.proof_hash=v['result_sha256']
        self.owners,self.phases=validate_clock(self.commands,self.result,self.bounds,self.profile,self.meta)
        self.rail_by_robot,self.rail_by_seam=rail_metrics(self.phases,self.result['parks'])
        self.rail_speed_limit=station.config['planning_rail_speed_limit_m_s']
        if (not math.isfinite(self.rail_speed_limit) or self.rail_speed_limit<=0
                or any(v['max_speed_m_s']>self.rail_speed_limit+1e-7 for v in self.rail_by_robot.values())):
            raise ValueError('该批次的导轨速度超出场景规划上限。')
        self.active=set(self.meta['seams'])-DEFERRED
        if len(self.active)!=161 or set(self.meta['deferred'])!=DEFERRED:
            raise ValueError('源工站目录与已确认的 161 条活动胶路不一致。')
        ids=request.get('seam_ids')
        if ids is not None and (len(ids)!=161 or set(ids)!=self.active):
            raise ValueError('全路径批次需选入全部 161 条活动胶路。')
        self.binding=dict(rail_profile=self.profile,rail_bounds_m=self.bounds,comparison_variant=self.variant,
            planning_algorithm_id=PLANNER,scene_id=station.scene_id,source_sha256=self.source_sha,
            pose_fingerprint=station.pose_fingerprint,commands_sha256=self.id_hash,result_sha256=self.proof_hash,metadata_sha256=sha(m))

    def dispatch(self,solve_allocation=False):
        problem=self.result_path.with_name('schedule_problem.json')
        if 'schedule_problem_sha256' not in self.result:
            raise ValueError('本批次未附可复算的候选与冲突记录，请更新对应规划资源。')
        checked_file(self.root,problem.relative_to(self.root.resolve()),self.result['schedule_problem_sha256'])
        data=load(problem);began=perf_counter()
        if self.variant==MULTI_ENTRY:
            source_file=checked_file(self.root,'field_3200/rail_aware/command_blocks.json',data.get('source_commands_sha256'))
            verify_multi_entry_rebuild(data,self.result,self.commands,self.owners,load(source_file))
            folder=self.result_path.parent
            allocation=load(checked_file(folder,'allocation.json',data['allocation_sha256']))
            catalog=load(checked_file(folder,'catalog.json',data['catalog_sha256']))
            packages=load(checked_file(folder,'闭环指令.json',catalog['commands_sha256']))
            verify_package_commands(data,self.result,self.commands,allocation,catalog,packages)
            idle={r:v['waiting_s'] for r,v in workload_metrics(self.phases).items()}
            info=live_multi_entry(catalog,allocation.get('solver_result',allocation)) if solve_allocation else dict(
                dispatch_method='reopened_verified_multi_entry_clock',fresh_geometry_evaluation=False)
            return dict(**info,dispatch_wall_s=perf_counter()-began,robot_wait_s=idle,
                        selected_package_count=len(data['selected_package_ids']),allocation_sha256=data['allocation_sha256'],
                        catalog_sha256=data['catalog_sha256'],schedule_problem_sha256=self.result['schedule_problem_sha256'])
        base_variant=self.variant
        delay=dict.fromkeys(ROBOTS,0.)
        segment_bounds={}
        if self.variant in DERIVED_VARIANTS:
            base_variant=data['source_variant']
            permitted=('rail_augmented',) if self.variant=='productive' else ('rail_aware','cross_side')
            source_profile=data.get('source_profile',self.profile)
            if source_profile not in PROFILES:
                raise ValueError('分配来源工况不在当前实验配置中。')
            base_folder=self.root/source_profile/base_variant
            if base_variant not in permitted or data['source_commands_sha256']!=sha(base_folder/'command_blocks.json'):
                raise ValueError('四枪批次的轨位分配依据已变化。')
            delay=data.get('robot_delay_s',delay)
            if set(delay)!=set(ROBOTS) or any(not math.isfinite(v) or v<0 for v in delay.values()):
                raise ValueError('四机协同启动时刻无效。')
            if data.get('segment_start_s'):
                source=load(base_folder/'command_blocks.json')
                assigned={j['candidate_id']:j for j in self.commands['assignments']}
                replaced=set(data.get('replaced_members',[]))
                if not replaced.issubset({j['seam'] for j in data.get('new_jobs',[])}):
                    raise ValueError('移入协同工序的原胶路缺少完整替代指令。')
                for j in source['assignments']:
                    cid=j['candidate_id'];sid=j['seam_id']
                    if sid in replaced:continue
                    p=assigned[cid];t=data['segment_start_s'][cid]
                    if (not math.isfinite(t) or t<0 or abs(t-p['start_s'])>1e-7
                            or abs(p['end_s']-t-(j['end_s']-j['start_s']))>1e-7 or sid!=p['seam_id']
                            or j['robot_id']!=p['robot_id'] or source['routes'][cid]!=self.commands['routes'][cid]):
                        raise ValueError('分阶段同步改变了原始加工指令或持续时间。')
                    lo,hi=segment_bounds.get(sid,(t,p['end_s']))
                    segment_bounds[sid]=(min(lo,t),max(hi,p['end_s']))
        if base_variant=='rail_augmented':base_variant='rail_aware'
        if base_variant=='rail_aware':
            from rail_pairing import select_pairs
            selected=[list(pair) for pair in select_pairs(data['pair_offers'])]
            measured={tuple(sorted(m['seam'] for m in group)) for group in data['members'].values()}
            if selected!=data['selected_pairs'] or set(map(tuple,selected))!=measured:
                raise ValueError('导轨转场方案与已核验的七轴连接不一致。')
        def admissibility(c,start,prior,old,variant):
            key=clash_key(c,start,prior,old)
            value=data['clashes'].get(key)
            if type(value) is not bool:raise ValueError('新增时间窗尚无几何核验记录。')
            return value
        jobs,waiting,feedback=choose_schedule(data['modes'],base_variant,admissibility)
        waiting={rid:waiting.get(rid,0.)+delay[rid] for rid in ROBOTS}
        from cross_side_scheduler import mode_key
        matched=set()
        for t,c in jobs:
            t+=delay[c['robot']]
            members=data.get('members',{}).get(mode_key(c),[dict(seam=c['seam'],begin=0.,end=c['duration'])])
            for m in members:
                sid=m['seam'];row=self.result['per_seam'][sid]
                if self.variant in SYNC_VARIANTS and sid in data.get('replaced_members',[]):continue
                begin=data.get('seam_start_s',{}).get(sid,t+m['begin']) if self.variant in SYNC_VARIANTS else t+m['begin']
                end=begin+m['end']-m['begin']
                begin,end=segment_bounds.get(sid,(begin,end))
                if (sid in matched or self.owners[sid]!=c['robot'] or row['tool_symbol']!=m.get('port',c['port'])
                    or not math.isfinite(begin) or begin<0 or abs(begin-row['starts_at_s'])>1e-7 or abs(end-row['ends_at_s'])>1e-7):
                    raise ValueError('重新计算产生了未经几何复核的执行方案。')
                matched.add(sid)
        for j in data.get('new_jobs',[]) if self.variant in DERIVED_VARIANTS else []:
            sid=j['seam'];row=self.result['per_seam'][sid]
            if (sid in matched or j['robot']!=self.owners[sid] or row['tool_symbol']!=j['port']
                    or abs(j['begin']-row['starts_at_s'])>1e-7 or abs(j['end']-row['ends_at_s'])>1e-7):
                raise ValueError('补充胶路分配与其七轴指令不匹配。')
            matched.add(sid)
        if matched != self.owners.keys():raise ValueError('重新分配的覆盖清单与已核验时间表不一致。')
        if self.variant in DERIVED_VARIANTS:
            totals=dict.fromkeys(ROBOTS,0.);ends=dict.fromkeys(ROBOTS,0.)
            for rid,_,_,_,_,t,b in self.phases:
                totals[rid]+=b['t_s'][-1];ends[rid]=max(ends[rid],t+b['t_s'][-1])
            waiting={rid:max(0.,ends[rid]-totals[rid]) for rid in ROBOTS}
        return dict(dispatch_wall_s=perf_counter()-began,conflict_retries=len(feedback),robot_wait_s=waiting,
            dispatch_method='live_dispatch_cached_geometry',schedule_problem_sha256=self.result['schedule_problem_sha256'])

    def verify_trace(self):
        trace=self.result_path.with_name('six_pairs.csv.gz')
        checked_file(self.root,trace.relative_to(self.root.resolve()),self.result['trace_sha256'])
        keys={a+'-'+b for a,b in combinations(ROBOTS,2)}
        last={p:None for p in keys};mins=dict.fromkeys(keys,float('inf'));n=dict.fromkeys(keys,0)
        # These stored distances come from the CAD solver; the desktop reopens
        # their per-pair timestamps and bounds before releasing the plan.
        with gzip.open(trace,'rt',encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                p=row['robot_a']+'-'+row['robot_b'];t=float(row['t_s']);gap=float(row['lower_bound_m'])
                if (p not in keys or not math.isfinite(t) or not math.isfinite(gap) or gap<.007-1e-10
                    or (last[p] is None and abs(t)>1e-8)
                    or (last[p] is not None and not 0<t-last[p]<=self.result['sample_period_s']+2e-8)):
                    raise ValueError('逐时净距记录存在缺段、重复或未通过的机械臂对。')
                last[p]=t;mins[p]=min(mins[p],gap);n[p]+=1
        if any(n[p]!=self.result['time_count'] or abs(last[p]-self.result['duration_s'])>1e-7
               or abs(mins[p]-self.result['minimum_pair_m'][p])>1e-8 for p in keys):
            raise ValueError('逐时复算与批次报告不一致。')
        return dict(pair_samples=sum(n.values()),sample_period_s=self.result['sample_period_s'],trace_sha256=self.result['trace_sha256'])

    def describe(self):
        rows=[]
        for sid,rid in sorted(self.owners.items()):
            src=self.meta['seams'][sid]; details=self.result['per_seam'][sid]
            if details['robot_id']!=rid:raise ValueError('执行臂与时序不匹配。')
            rows.append({**details,**self.rail_by_seam[sid],'seam_id':sid,'source_robot_id':src['source_robot_id'],'status':'certified'})
        windows=self.result.get('sync_windows',[])
        for w in windows:
            begin,end=w['start_s'],w['end_s']
            if not (math.isfinite(begin) and math.isfinite(end) and 0<=begin<end<=self.result['duration_s']+1e-8
                    and abs(w['duration_s']-(end-begin))<1e-7 and set(w['seams'])==set(ROBOTS)):
                raise ValueError('四枪共同工艺区间缺少时间或机械臂记录。')
            for rid,sid in w['seams'].items():
                if not any(r==rid and s==sid and phase=='dispense' and t<=begin+1e-7 and t+b['t_s'][-1]>=end-1e-7
                           for r,s,_,_,phase,t,b in self.phases):
                    raise ValueError('四枪展示区间包含空程、等待或枪状态不匹配。')
        if self.variant in SYNC_VARIANTS and not windows:
            raise ValueError('该排程未取得四台机械臂同时沿胶运动的有效区间。')
        return dict(**self.binding,process_reference='source_command',assignments=rows,active_count=len(self.active),
            sync_windows=windows,four_glue_time_s=sum(w['duration_s'] for w in windows),portal_metadata=self.meta.get('windows',{}),
            covered_count=len(rows),pending_count=len(self.active)-len(rows),deferred_count=len(DEFERRED),
            pending_ids=sorted(self.active-self.owners.keys()),deferred_ids=sorted(DEFERRED),
            rail_by_robot=self.rail_by_robot,rail_speed_limit_m_s=self.rail_speed_limit,
            rail_limits_calibrated=False,experimental_layout=(self.profile=='layout_3200'),
            workload_by_robot=workload_metrics(self.phases),
            makespan_s=self.result['duration_s'],minimum_interrobot_mm=1000*min(self.result['minimum_pair_m'].values()),
            has_complete_schedule=len(self.active)==len(rows))

    def current(self,run_id,action):
        record=load(run_file(self.st,run_id))['summary']
        if (record.get('action')!=action or record.get('run_id')!=run_id
                or any(record.get(k)!=v for k,v in self.binding.items())):
            raise ValueError('工况、场景或规划证据已变更，请重新分配。')
        return record

    def handle(self, action):
        current_id=self.st.results_dir/'cross_side_current_allocation.json'
        if action=='cross_allocate':
            out={**self.describe(),**self.dispatch(solve_allocation=True),'action':action,'run_id':uuid4().hex,'replay_ready':False}
            self.save(run_file(self.st,out['run_id']),{'summary':out})
            self.save(current_id,{'run_id':out['run_id']})
            return out
        aid=self.req.get('allocation_run_id'); assigned=self.current(aid,'cross_allocate')
        if self.variant==MULTI_ENTRY and assigned.get('live_milp_optimal') is not True:
            raise ValueError('请先使用当前版本重新执行任务分配，以取得在线求解证明。')
        if load(current_id)['run_id']!=aid:raise ValueError('已有新的分配批次，请使用最新方案。')
        if action=='cross_plan':
            out={**self.describe(),**self.dispatch(),**self.verify_trace(),'action':action,'run_id':uuid4().hex,'allocation_run_id':aid,
                 'replay_ready':bool(self.owners),'verification_scope':'offline_geometry_common_clock'}
            self.save(run_file(self.st,out['run_id']),{'summary':out})
            return out
        record=self.current(self.req.get('run_id'),'cross_plan')
        if record['allocation_run_id']!=aid:raise ValueError('回放与当前分配不一致。')
        from kinematics import np
        from source_contract import configure_arm
        from kinematics import load_arm
        model,robots=model_data(self.st,{tool for _,_,_,tool,*_ in self.phases if tool})
        for rid,rob in robots.items():
            v=self.result['parks'][rid];q=v['q'] if isinstance(v,dict) else v
            p,ax,tip=configure_arm(load_arm(rid),rid).process_point(np.array(q))
            rob.update(park_q=q,park_world_tcp_m=p.tolist(),park_world_outlet_m=tip.tolist(),park_world_spray_axis=ax.tolist())
        packed=[]; tracks=[]
        for rid,sid,cid,tool,phase,start,b in self.phases:
            end=start+b['t_s'][-1]
            tracks.append(dict(robot_id=rid,seam_id=sid,candidate_id=cid,tool_symbol=tool,
                start_s=start,end_s=end,phases=[dict(name=phase,start_s=start,end_s=end,sample_count=len(b['q']),sample_offset=len(packed))]))
            packed.extend([[t,*x] for t,x in zip(b['t_s'],b['q'])])
        return encode_playback(dict(**self.binding,id=record['run_id'],run_id=record['run_id'],allocation_run_id=aid,
            playback_id=uuid4().hex,active_robot_ids=sorted(set(self.owners.values())),hold_previous=True,start_s=0.,
            duration_s=self.result['duration_s'],robots=robots,kinematics=model,trajectories=tracks),packed)

    def export(self, record):
        self.current(record['run_id'],record['action'])
        rows=record['assignments'];cols=['seam_id','robot_id','source_robot_id','target_side','robot_side','is_cross_side','entry_window','exit_window','tool_symbol']
        cols += ['rail_entry_m','rail_exit_m','rail_transfer_m','rail_during_glue_m','starts_at_s','ends_at_s']
        files={'assignments.csv':csv_data(cols,([a.get(k) for k in cols] for a in rows)),
               'run.json':json.dumps(record,ensure_ascii=False,indent=2),
               'verification.json':self.result_path.read_text(encoding='utf-8-sig')}
        if 'rail_by_robot' in record:
            rail_cols=['initial_e1_m','terminal_e1_m','travel_m','air_m','dispensing_m','return_after_last_m','max_speed_m_s']
            files['rail_metrics.csv']=csv_data(['robot_id',*rail_cols],([rid,*[m[k] for k in rail_cols]] for rid,m in record['rail_by_robot'].items()))
        if 'workload_by_robot' in record:
            load_cols=['seams','dispense_s','air_phase_s','waiting_s','finish_s']
            files['robot_workloads.csv']=csv_data(['robot_id',*load_cols],
                ([rid,*[m[k] for k in load_cols]] for rid,m in record['workload_by_robot'].items()))
        if record.get('sync_windows'):
            files['four_glue_windows.csv']=csv_data(['start_s','end_s','duration_s',*ROBOTS],
                ([w['start_s'],w['end_s'],w['duration_s'],*[w['seams'][r] for r in ROBOTS]] for w in record['sync_windows']))
        if record['action']=='cross_plan':
            files['command_blocks.json']=self.command_path.read_text(encoding='utf-8-sig')
            events=[];samples={r:[] for r in ROBOTS};ends=dict.fromkeys(ROBOTS,0.)
            for rid,sid,cid,tool,phase,start,b in self.phases:
                stop=start+b['t_s'][-1];glue=phase=='dispense'
                def event(t,code,mode,on):
                    events.append((t,rid,sid,cid,mode,code,int(on),tool or ''))
                if start>ends[rid]+1e-8:
                    event(ends[rid],'WAIT_START','hold',False);event(start,'WAIT_END','hold',False)
                for code in (['MOTION_START','GLUE_ON','GLUE_START'] if glue else ['MOTION_START','AIR_MOVE_START']):
                    event(start,code,phase,glue and code!='MOTION_START')
                for i,(u,x) in enumerate(zip(b['t_s'],b['q'])):
                    samples[rid].append([start+u,sid,cid,phase,int(glue),tool,rid,i,*x])
                for code in (['GLUE_END','GLUE_OFF','MOTION_END'] if glue else ['AIR_MOVE_END','MOTION_END']):
                    event(stop,code,phase,glue and code=='GLUE_END')
                ends[rid]=stop
            for rid,t in ends.items():
                if t<record['makespan_s']-1e-8:
                    events.extend([(t,rid,'','','hold','WAIT_START',0,''),(record['makespan_s'],rid,'','','hold','WAIT_END',0,'')])
            events.sort(key=lambda e:(e[0],e[1]))
            files['events.csv']=csv_data(['sequence','sim_time_s','robot_id','seam_id','candidate_id','phase','event_code','simulated_gun_on','tool_symbol'],([i,*e] for i,e in enumerate(events,1)))
            for rid in ROBOTS:
                files['trajectory_'+rid+'.csv']=csv_data(['sim_time_s','seam_id','candidate_id','phase','simulated_gun_on','tool_symbol','robot_id','knot','rail_m',*[f'q{i}_rad' for i in range(1,7)]],samples[rid])
        return {'run_id':record['run_id'],'files':[{'name':k,'content':v} for k,v in files.items()]}
