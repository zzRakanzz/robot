"""Review-only adapter for a separately signed source-zero rail configuration.

No module-level rail table is modified. Old profiles retain their original path.
Actual joint-clock evidence is reused only for the identical selected package IDs.
The MILP minimizes the maximum service load, a lower bound on actual makespan;
actual candidate clocks are ranked separately by coverage then verified makespan.
"""
from copy import copy, deepcopy
from pathlib import Path
from time import perf_counter
import bisect, csv, gzip, hashlib, json, math

from cross_side_batch import (CrossSideBatch, PLANNER, MULTI_ENTRY, ROBOTS, DEFERRED,
    load, sha, checked_file, validate_clock, rail_metrics, workload_metrics,
    verify_package_commands, csv_data)
from dynamic_playback import model_data

PROFILE='source_zero_symmetric_3200_v1'
CONFIG_SHA='aad39b36444c98a5fd8960abff344a0f045b06cb949a259322f13cb2e00306b2'
def local_evidence_root(value):
    # Local evidence is immutable and path-bound. The Win32 extended prefix
    # lets a deep extraction directory retain the same content and SHA checks.
    import os
    result = Path(value).resolve()
    prefix = chr(92)*2 + '?' + chr(92)
    if os.name == 'nt' and not str(result).startswith(prefix):
        result = Path(prefix + str(result))
    return result

DATA=local_evidence_root(Path(__file__).with_name('source_zero_data'))
ORDER=['coverage','bottleneck_workload','regularization']

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def file_at(root,entry):
    return checked_file(root,entry['file'],entry['sha256'])

def load_fixture(root):
    root=local_evidence_root(root)
    index=load(root/'index.json')
    if (index.get('schema')!='source-profile-review-index/v1' or index.get('profile')!=PROFILE
        or index.get('variant')!=MULTI_ENTRY or index.get('configuration_sha256')!=CONFIG_SHA
        or index.get('production_published') is not False):
        raise ValueError('新工况必须通过独立、未发布的绑定索引载入。')
    policy=index.get('policy',{})
    if (policy.get('objective_order')!=ORDER or policy.get('prioritize_mirror') is not False
        or policy.get('makespan_slack_s')!=0 or policy.get('actual_clock_selection')!='coverage_first_then_verified_makespan'
        or policy.get('service_bottleneck_is_actual_makespan') is not False):
        raise ValueError('新工况的覆盖优先目标或实际节拍口径被修改。')
    files={k:file_at(root,v) for k,v in index['files'].items()}
    cfg=load(files['config'])
    if (sha(files['config'])!=CONFIG_SHA or cfg['profile']!=PROFILE
        or set(cfg['parks'])!=set(ROBOTS) or set(cfg['rail_bounds_m'])!=set(ROBOTS)):
        raise ValueError('配置、待机位或导轨区间绑定不完整。')
    return index,files,cfg

def source_model(station,cfg):
    shadow=copy(station)
    shadow.parks=deepcopy(cfg['parks'])
    model,robots=model_data(shadow,station.tools)
    for rid,r in robots.items():
        # The GLB root is baked at the source CAD reference E1. planChain
        # subtracts that reference from current q[0]; parks are not references.
        if r['preview_e1_m'] != station.robots[rid]['preview_e1_m']:
            raise ValueError('CAD asset rail reference changed')
        if r['park_q'] != cfg['parks'][rid]['q']:
            raise ValueError('Initial pose differs from the selected configuration')
    return {'kinematics':model,'robots':robots}

def stage_objectives(catalog,plan):
    from multi_entry_allocator import MIRROR
    close=lambda a,b:math.isclose(a,b,abs_tol=1e-5,rel_tol=1e-9)
    stages=plan.get('solver_stages',[])
    if (plan.get('prioritize_mirror') is not False or plan.get('objective_order')!=ORDER
        or not plan.get('lexicographic_optimality_proven') or plan.get('makespan_slack_s')!=0
        or [s.get('stage') for s in stages]!=ORDER
        or any(s.get('status')!='optimal' or s.get('solver_code')!=0
            or not close(s['retained_objective'],s['mip_dual_bound']) for s in stages)):
        raise ValueError('必须证明覆盖优先、服务瓶颈其次的最优分配；不接受镜像优先或超时结果。')
    candidates={p['package_id']:p for p in catalog['packages']}
    owners={};loads=dict.fromkeys(ROBOTS,0.);air=0.;pids=[]
    for chosen in plan['selected_packages']:
        pid=chosen['package_id'];pids.append(pid);p=candidates.get(pid)
        if not p or not p.get('verified') or not p.get('proof_refs'):
            raise ValueError('分配引用了缺少新鲜静态证据的运动包。')
        r=p['robot_id'];loads[r]+=p['duration_s'];air+=p['air_s']
        for sid in p['seam_ids']:
            if sid in owners or sid not in catalog['active_ids'] or sid in DEFERRED:
                raise ValueError('任务重复、非活动或处于闭门暂缓清单。')
            if plan['per_seam'].get(sid)!={'robot_id':r,'package_id':pid}:
                raise ValueError('闭环包与逐条分配不一致。')
            owners[sid]=r
    if len(pids)!=len(set(pids)) or set(owners)!=set(plan['per_seam']):
        raise ValueError('运动包重复或分配覆盖不完整。')
    weights=plan['weights'];pref=catalog.get('preferred_robots',{})
    mirror=sum(a in owners and b in owners and MIRROR[owners[a]]!=owners[b] for a,b in catalog['mirror_pairs'])
    zone=sum(bool(pref.get(s)) and r not in pref[s] for s,r in owners.items())
    values=[-len(owners),max(loads.values()),mirror*weights['mirror_penalty_s']+zone*weights['zone_penalty_s']+air*weights['air_weight']]
    if (plan['coverage']!=len(owners) or not close(values[1],plan['service_bottleneck_s'])
        or not close(values[1],plan['min_maximum_service_load_s'])
        or any(not close(v,s['retained_objective']) for v,s in zip(values,stages))):
        raise ValueError('所选运动包的目标值与求解证明不匹配。')
    return dict(zip(ORDER,values))

class SourceZeroBatch(CrossSideBatch):
    def __init__(self,station,request,save,data_root=DATA):
        if (station.process_reference!='source_command' or request.get('rail_profile')!=PROFILE
            or request.get('comparison_variant')!=MULTI_ENTRY or request.get('planning_algorithm_id')!=PLANNER):
            raise ValueError('新工况只接受原RAPID工艺和显式的多入口分配入口。')
        if request.get('configuration_sha256',CONFIG_SHA)!=CONFIG_SHA:
            raise ValueError('请求仍引用旧配置，不能跨工况复用。')
        self.root=local_evidence_root(data_root);self.req=request;self.save=save
        self.profile=PROFILE;self.variant=MULTI_ENTRY
        self.index,self.files,self.cfg=load_fixture(self.root)
        self.st=copy(station);self.st.parks=deepcopy(self.cfg['parks'])
        self.meta=load(self.files['metadata']);self.result_path=self.files['result'];self.command_path=self.files['commands']
        self.result=load(self.result_path);self.commands=load(self.command_path)
        self.bounds=self.cfg['rail_bounds_m'];self.id_hash=sha(self.command_path);self.proof_hash=sha(self.result_path)
        self.source_sha=sha(station.root/'source/source_station.json')
        identities={'source_sha256':self.source_sha,'pose_fingerprint':station.pose_fingerprint,
                    'simulation_contract_sha256':station.simulation_contract_sha256}
        if any(self.cfg.get(k)!=v or self.result.get(k)!=v for k,v in identities.items()):
            raise ValueError('新配置与当前场景、源工艺或运动学定义不同。')
        if (self.meta['source_sha256']!=self.source_sha or self.result.get('configuration_sha256')!=CONFIG_SHA
            or self.result.get('profile')!=PROFILE or self.result['parks']!=self.cfg['parks']
            or self.result['rail_bounds_m']!=self.bounds or self.result['commands_sha256']!=self.id_hash
            or self.result['schedule_problem_sha256']!=sha(self.files['problem'])
            or self.result['trace_sha256']!=sha(self.files['trace'])
            or not 0<self.result['sample_period_s']<=.025000001
            or not self.result.get('endpoint_continuity_checked') or not self.result.get('all_six_pairs_checked')):
            raise ValueError('新工况的完整路线、待机、原节点或25ms六对证据未绑定。')
        self.owners,self.phases=validate_clock(self.commands,self.result,self.bounds,PROFILE,self.meta)
        if any(len(b['q'])<2 for *_,b in self.phases):raise ValueError('每段必须含至少两个真实时间节点。')
        self.rail_by_robot,self.rail_by_seam=rail_metrics(self.phases,self.result['parks'])
        self.rail_speed_limit=station.config['planning_rail_speed_limit_m_s']
        if (not math.isfinite(self.rail_speed_limit) or self.rail_speed_limit<=0
            or any(v['max_speed_m_s']>self.rail_speed_limit+1e-7 for v in self.rail_by_robot.values())):
            raise ValueError('实际七轴指令超出导轨速度设置。')
        self.active=set(self.meta['seams'])-DEFERRED
        if len(self.active)!=161 or set(self.meta['deferred'])!=DEFERRED:
            raise ValueError('原161条活动任务与3条闭门暂缓任务不一致。')
        ids=request.get('seam_ids')
        if ids is not None and (len(ids)!=161 or set(ids)!=self.active):raise ValueError('任务集已改变，需重新生成对应核验批次。')
        self.binding=dict(rail_profile=PROFILE,rail_bounds_m=self.bounds,comparison_variant=MULTI_ENTRY,
            configuration_sha256=CONFIG_SHA,parks=self.cfg['parks'],park_sha256=canonical_sha(self.cfg['parks']),
            allocation_policy_sha256=canonical_sha(self.index['policy']),planning_algorithm_id=PLANNER,
            scene_id=station.scene_id,**identities,commands_sha256=self.id_hash,result_sha256=self.proof_hash,
            metadata_sha256=sha(self.files['metadata']),evidence_index_sha256=sha(self.root/'index.json'))
        self.check_evidence()

    def referenced(self,ref):
        entry=self.index['evidence_refs'].get(ref['path'])
        if not entry or entry['sha256']!=ref['sha256']:raise ValueError('隔离数据缺少所需的签发来源引用。')
        return file_at(self.root,entry)

    def check_evidence(self):
        for name,digest in self.result['source_receipts_sha256'].items():
            p=self.referenced({'path':name,'sha256':digest})
            if name.endswith('/admission.json'):
                data=load(p)
                if data.get('configuration_sha256')!=CONFIG_SHA or data.get('profile')!=PROFILE:
                    raise ValueError('候选静态证据仍属于旧工况。')
                if data.get('parks')!=self.cfg['parks'] or data.get('rail_bounds_m')!=self.bounds:
                    raise ValueError('静态准入未绑定新待机位或新导轨。')
                for motion in data.get('admitted',[]):
                    if not motion.get('fresh_package_audit',{}).get('passed'):
                        raise ValueError('运动包没有新工况的独立静态准入。')
        for ref in self.result['final_clearance_evidence']:
            proof=load(self.referenced(ref))
            if (proof.get('passed') is not True or proof.get('configuration_sha256')!=CONFIG_SHA
                or proof.get('commands_sha256')!=self.id_hash or proof.get('trace_sha256')!=self.result['trace_sha256']):
                raise ValueError('临界区复核未通过或不属于当前命令。')
        if not math.isfinite(self.result['refined_minimum_pair_m']) or self.result['refined_minimum_pair_m']<.007-1e-10:
            raise ValueError('加密后的双臂净距不合格。')
        self.referenced(self.result['code'])
        portal_ref=self.result['absolute_portal_passages']
        if sha(self.files['portals'])!=portal_ref['sha256']:raise ValueError('入口事件不是本时间表的来源。')
        portals=load(self.files['portals'])
        if (portals.get('configuration_sha256')!=CONFIG_SHA
            or portals.get('commands_sha256_semantic')!=canonical_sha(self.commands)):
            raise ValueError('入口事件未绑定新配置及实际命令。')
        for e in portals['observations']:
            if (e.get('time_basis')!='station_absolute_simulation_seconds' or e['robot_id'] not in ROBOTS
                or not math.isfinite(e['time_s']) or not 0<=e['time_s']<=self.result['duration_s']):
                raise ValueError('入口事件必须采用共同时间表绝对秒数。')
        self.portals=portals

    def dispatch(self,solve_allocation=False):
        problem=load(self.files['problem']);catalog=load(self.files['catalog']);signed=load(self.files['allocation']);book=load(self.files['book'])
        if (problem['configuration_sha256']!=CONFIG_SHA or catalog['profile']!=PROFILE
            or problem['allocation_sha256']!=sha(self.files['allocation'])
            or problem['catalog_sha256']!=sha(self.files['catalog'])
            or catalog['commands_sha256']!=sha(self.files['book'])):
            raise ValueError('分配和完整运动包版本不一致。')
        objectives=stage_objectives(catalog,signed)
        verify_package_commands(problem,self.result,self.commands,signed,catalog,book)
        details=dict(dispatch_method='signed_package_rebuild',dispatched_seams=len(self.owners),
            schedule_problem_sha256=sha(self.files['problem']),catalog_sha256=sha(self.files['catalog']),
            allocation_objective_order=ORDER,service_load_lower_bound_s=signed['service_bottleneck_s'],
            actual_makespan_s=self.result['duration_s'],actual_clock_objective='coverage_then_verified_makespan',
            execution_selected_package_ids=sorted(p['package_id'] for p in signed['selected_packages']))
        if solve_allocation:
            from multi_entry_allocator import allocate
            weights=signed['weights'];start=perf_counter()
            fresh=allocate(catalog,prioritize_mirror=False,makespan_slack_s=0.,**weights)
            elapsed=perf_counter()-start
            live=stage_objectives(catalog,fresh)
            live_ids=sorted(p['package_id'] for p in fresh['selected_packages'])
            if (live_ids!=details['execution_selected_package_ids'] or fresh['per_seam']!=signed['per_seam']
                or fresh['canonical_catalog_sha256']!=signed['canonical_catalog_sha256']
                or fresh['input_commands_sha256']!=signed['input_commands_sha256']
                or any(not math.isclose(live[k],objectives[k],abs_tol=1e-5,rel_tol=1e-9) for k in ORDER)):
                raise ValueError('在线解与已核验闭环集合不同，必须重新排程并核验，不能套用旧回放。')
            details.update(dispatch_method='live_coverage_service_milp_with_identical_signed_packages',
                live_milp_optimal=True,live_milp_solver_s=elapsed,live_milp_objective_values=live,
                live_milp_stage_proofs=fresh['solver_stages'],geometry_reuse_basis='identical_selected_packages',
                fresh_geometry_evaluation=False)
        return details

    def verify_trace(self):
        out=super().verify_trace()
        # Include every actual phase knot, in addition to the uniform <=25ms grid.
        times={a+'-'+b:[] for i,a in enumerate(ROBOTS) for b in ROBOTS[i+1:]}
        with gzip.open(self.files['trace'],'rt',encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                times[row['robot_a']+'-'+row['robot_b']].append(float(row['t_s']))
        for grid in times.values():
            for *_,start,b in self.phases:
                for local in b['t_s']:
                    t=start+local;i=bisect.bisect_left(grid,t)
                    if not any(abs(grid[j]-t)<=1e-7 for j in (i-1,i) if 0<=j<len(grid)):
                        raise ValueError('六对核验遗漏了实际指令端点。')
        out.update(configuration_sha256=CONFIG_SHA,original_command_knots_checked=True,
                   refined_minimum_interrobot_mm=1000*self.result['refined_minimum_pair_m'])
        return out

    def describe(self):
        out=super().describe()
        out.update(zero_offset_confirmed=True,rail_limits_calibrated=False,experimental_layout=True,
            profile_label='源外轴零点一致 · 3.2 m 名义区间',absolute_portal_passages=deepcopy(self.portals),
            source_geometry_scope='sampled_geometric_command_validation_not_PhysX_tracking_or_real_robot',
            release_status='isolated_review_candidate',production_published=False,
            actual_working_robot_ids=sorted(set(self.owners.values())))
        return out

    def handle(self,action):
        out=super().handle(action)
        if action=='cross_playback':
            initial=source_model(self.st,self.cfg)
            out.update(robots=initial['robots'],kinematics=initial['kinematics'],
                absolute_portal_passages=deepcopy(self.portals),rail_limits_calibrated=False,
                zero_offset_confirmed=True,covered_count=len(self.owners),active_count=161,
                pending_count=161-len(self.owners),sync_windows=self.result.get('sync_windows',[]))
        return out

    def export(self,record):
        out=super().export(record)
        for name,data in [('configuration.json',self.cfg),('allocation_policy.json',self.index['policy']),
            ('absolute_portal_passages.json',self.portals)]:
            out['files'].append({'name':name,'content':json.dumps(data,ensure_ascii=False,indent=2)})
        return out

def batch_for(station,request,save):
    if request.get('rail_profile')==PROFILE:return SourceZeroBatch(station,request,save)
    return CrossSideBatch(station,request,save)

def enrich_catalog(station,catalog):
    """Keep old catalog and default profile intact; explicit selection only."""
    index,files,cfg=load_fixture(DATA)
    # Full constructor validates scene identities and signed evidence before enabling.
    batch=SourceZeroBatch(station,{'rail_profile':PROFILE,'comparison_variant':MULTI_ENTRY,
        'planning_algorithm_id':PLANNER},lambda *args:None)
    out=deepcopy(catalog)
    out.setdefault('cross_side_variants_by_profile',{})[PROFILE]=[MULTI_ENTRY]
    out.setdefault('cross_side_rail_bounds_by_profile',{})[PROFILE]=cfg['rail_bounds_m']
    out.setdefault('cross_side_profile_configs',{})[PROFILE]={
        'configuration_sha256':CONFIG_SHA,'rail_bounds_m':cfg['rail_bounds_m'],'parks':cfg['parks'],
        'zero_offset_confirmed':True,'rail_limits_calibrated':False,
        'display_initial_pose':source_model(station,cfg),'covered_count':len(batch.owners),'active_count':161,
        'actual_working_robot_ids':sorted(set(batch.owners.values())),
        'release_status':'isolated_review_candidate','production_published':False,
        'default_for_new_install':bool(index.get('default_for_new_install',False))}
    return out


# PROCESS_AUDIT_DESKTOP_V1
from process_audit_runtime import load_process_audit, attach_process_audit, append_audit_export, select_route_domain

_RouteGeometrySourceZeroBatch = SourceZeroBatch
class SourceZeroBatch(_RouteGeometrySourceZeroBatch):
    """Original geometry remains available as comparison, never process acceptance."""
    def __init__(self, station, request, save, data_root=DATA):
        super().__init__(station, request, save, data_root=data_root)
        self.process_audit, self.process_audit_state = load_process_audit(
            self.root, self.cfg, self.result, self.source_sha,
            station.pose_fingerprint, station.simulation_contract_sha256, self.active)
        self.process_audit = select_route_domain(self.process_audit, request)
        self.binding['execution_domain'] = self.process_audit['execution_domain']
        self.binding['route_simulation_scope_sha256'] = self.process_audit['route_simulation']['scope_sha256']
        self.binding['process_audit_sha256'] = self.process_audit['snapshot_sha256']
        self.binding['process_audit_state_sha256'] = self.process_audit['full_state_sha256']
        if request.get('execution_domain') == 'formal_process' and not self.process_audit['formal_processing_enabled']:
            raise ValueError('尚无完整工艺核验子集；当前仅支持原RAPID路线几何对照。')

    def describe(self):
        return attach_process_audit(super().describe(), self.process_audit)

    def handle(self, action):
        return attach_process_audit(super().handle(action), self.process_audit)

    def export(self, record):
        from route_path_export import append_route_path_export
        return append_route_path_export(
            append_audit_export(super().export(record), self.process_audit, self.process_audit_state),
            self.st, self.cfg, self.phases, record, self.process_audit)

_route_geometry_enrich_catalog = enrich_catalog
def enrich_catalog(station, catalog):
    out = _route_geometry_enrich_catalog(station, catalog)
    index, files, cfg = load_fixture(DATA)
    meta = load(files['metadata'])
    payload, _ = load_process_audit(DATA, cfg, load(files['result']),
        sha(station.root/'source/source_station.json'), station.pose_fingerprint,
        station.simulation_contract_sha256, set(meta['seams'])-DEFERRED)
    attach_process_audit(out, payload)
    out['cross_side_profile_configs'][PROFILE]['process_audit_sha256'] = payload['snapshot_sha256']
    return out
