"""Finite real search of missing whole-bead modes under current independent rails."""
from pathlib import Path
from dataclasses import replace
from time import perf_counter
from math import ceil
import argparse, json, os, sys
from hashlib import sha256
from air_entry_path import V1_POLICY,V2_POLICY,entry_path_targets
from process_accuracy import process_tracking,SOURCE_POSITION_TOLERANCE_M,POLICY as POSITION_POLICY


def entry_lengths(options,curve,virtual_points):
    """Measure to the selected execution point after all endpoint revisions."""
    import numpy as np
    if not options:return []
    endpoints=np.array([u for _,_,u,_ in options],float)
    targets=curve.eval(endpoints)
    return [(anchor,tool,u,float(np.linalg.norm(target-virtual_points[tool,tuple(anchor['q7'])])))
            for (anchor,tool,u,_),target in zip(options,targets,strict=True)]


def reach_limited_start(arm,points,progress,nearest,spacing):
    """Start inverse continuation at the longest reach on a deep stroke."""
    import numpy as np
    if len(points)<2 or getattr(arm,'joint_count',0)!=6 or not getattr(arm,'rail_sign',0):
        return nearest
    base=arm.base_zero[:3,3]
    span=np.linalg.norm(arm.pivots[4]-arm.pivots[2])
    if span<=0 or np.min(np.abs(points[:,1]-base[1]))<span:return nearest
    delta=points-base
    delta[:,0]-=arm.rail_sign*np.clip(delta[:,0]/arm.rail_sign,*arm.rail_bounds)
    reach=np.linalg.norm(delta,axis=1)
    if np.ptp(reach)<=spacing:return nearest
    return float(progress[np.argmax(reach)])


def entry_order(continuing,distance,spacing,energy):
    # Compare the actual number of nominal entry steps. The human policy
    # distinguishes approaches requiring the same number of steps.
    return (not continuing,distance>.001,max(1,ceil(distance/spacing)),-energy,distance)


def corridor_timing(delta,radii,planner):
    """Time and sample a gun-off entry under the active station's limits."""
    import numpy as np
    tcp_travel=float(delta[0]+delta[1:]@radii)
    duration=1.05*max(.001,float(delta[0]/planner.rail_speed),
        float(np.max(delta[1:]/planner.velocity_limits)),tcp_travel/planner.air_speed)
    count=max(1,ceil(duration/.025),ceil(delta[0]/.004),ceil(float(delta[1:].max())/.01))
    return duration,count


def order_parked_targets(targets, points, robots, policy):
    """Rank a fresh IK search by whole-curve rail fit and working side.

    The input already contains eligible owners. This is only an ordering, never
    a feasibility certificate. For a mixed bead, integrate signed offset along
    its segments so changing the point density cannot flip the preferred arm.
    """
    import numpy as np
    xyz = np.asarray(points, dtype=float)
    center = policy['center_y_m']
    band = policy['classification_band_m']
    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    length = lengths.sum()
    mean_y = (float(lengths @ ((xyz[1:, 1] + xyz[:-1, 1]) / 2) / length)
              if length else float(xyz[0, 1]))
    offset = mean_y - center
    scores = {}
    for target in targets:
        rid = target['robot_id']
        robot = robots[rid]
        base = np.asarray(robot['world_from_base_zero_m'])[:3, 3]
        axis = np.asarray(robot['e1_world_displacement_per_m'], dtype=float)
        lo, hi = target['e1_bounds_m']
        # Projection onto the *registered*, finite axis, including negative E1 sign.
        norm = np.linalg.norm(axis)
        if norm:
            projection = (xyz - base) @ axis / (norm * norm)
            excess = float(np.max(np.abs(projection - np.clip(projection, lo, hi))) * norm)
        else:
            excess = 0.
        same_side = (policy['mode'] == 'opposite_side_required' and abs(offset) > band
                     and (float(base[1]) - center) * offset > 0.)
        scores[rid] = dict(max_axial_overrun_m=excess, same_side_as_mean=same_side)
    def priority(t):
        s = scores[t['robot_id']]
        return round(s['max_axial_overrun_m'], 9), s['same_side_as_mean']
    return sorted(targets, key=priority), scores


def cold_search_order(entries, robots, spacing, allowance):
    """Choose the first search direction, never infer geometric feasibility."""
    if not entries or any(e['q7'] != robots[e['robot_id']]['initial_q7'] for e in entries):
        return None
    outlets = {}
    for entry in entries:
        outlets.setdefault(entry['robot_id'], set()).add(entry['tool_symbol'])
    estimates = []
    for e in entries:
        share = allowance // len(outlets) // len(outlets[e['robot_id']])
        steps = ceil(e['distance_to_reference_m'] / spacing)
        if steps <= share:
            return None
        estimates.append(dict(robot_id=e['robot_id'], tool=e['tool_symbol'],
                              nominal_steps=steps, query_share=share))
    return dict(reason='park_only_entry_exceeds_first_outlet_share',
                options=estimates, connection_required=True)


def interrupted_follow_span(attempt,*,minimum=2/3):
    """Scheduling hint only. The original resume path checks every saved observation."""
    if not attempt or attempt.get('status')!='search_pending':return 0.
    failure=attempt.get('failure')or{}
    if failure.get('reason')!='search_budget_pending':return 0.
    prefix=failure.get('partial_point_follow')or{}
    u=prefix.get('source_u')or[]
    if (prefix.get('geometry_checked_nodes_only')is not True
            or len(u)<2 or len(u)!=len(prefix.get('q7')or[])
            or not all(0.<=a<b<=1. for a,b in zip(u,u[1:]))):
        return 0.
    span=u[-1]-u[0]
    return span if span>=minimum else 0.


def retained_entry_choice(attempt,anchors,bounds,reconnect):
    """Recover the original seed and direction even if an anchor was renumbered."""
    import numpy as np
    rid=attempt['robot_id']
    anchor=next((a for a in anchors if a['robot_id']==rid and a['q7']==attempt['seed_q7']
                 and a['tool_symbol']==attempt['entry_anchor_tool_symbol']),None)
    if anchor is None:anchor=reconnect()
    if anchor is None:return None
    rails=np.asarray(attempt['rail_controls_m'])
    if not np.all((rails>=bounds[0])&(rails<=bounds[1])):return None
    choice=(rails,attempt['axial_roll_rad'],attempt['world_tilt_rotvec_rad'],
            attempt['tool_symbol'],np.asarray(attempt['seed_q7']),attempt['continuous_branch_rank'])
    entry=(anchor,attempt['entry_source_u'],attempt['entry_direction_field'],attempt['entry_world_rotation_offset_rad'])
    return choice,entry


def reserve_nearby_follow(budgets, tool, done, total, used, elapsed=0., *, transfer=None):
    """Re-estimate a transferred arm's remaining cost when the final span slows down."""
    active = budgets[tool]
    quota = active['allocated_fresh_queries']
    seconds = active['allocated_wall_s']
    if quota <= 0 or seconds <= 0:
        return
    pressure = max(used / quota, elapsed / seconds)
    prior=active.get('nearby_share')
    if (prior and transfer and transfer.get('projected_from_robot') and pressure>=.8
            and active.get('actual_kinematic_attempts')==1 and not prior.get('tail_update')
            and 4*total<=5*done<5*total and done>prior['completed_points']):
        span=done-prior['completed_points']
        rate=max(used-prior['used_queries'],quota*(elapsed-prior['elapsed_s'])/seconds)/span
        need=ceil(max(used,quota*elapsed/seconds)+rate*(total-done))-quota
        if need<=0:return
        granted=0
        for name,row in budgets.items():
            if name==tool or row['actual_kinematic_attempts']:continue
            available=row['allocated_fresh_queries']
            original=available+row.get('lent_queries',0)
            amount=min(available-ceil(original/3),need-granted)
            if amount<=0:continue
            duration=row['allocated_wall_s']*amount/available
            row['allocated_wall_s']-=duration
            row['allocated_fresh_queries']-=amount
            row['lent_queries']=row.get('lent_queries',0)+amount
            active['allocated_wall_s']+=duration
            active['allocated_fresh_queries']+=amount
            granted+=amount
        prior['tail_update']=dict(completed_points=done,used_queries=used,estimated_extra=need,borrowed_queries=granted)
        return
    if (done <= 0 or 3*done < total or done >= total or pressure < .75
            or active.get('nearby_share') or active.get('actual_kinematic_attempts') != 1):
        return
    # A transferred posture can start anywhere. Require actual progress on the
    # receiving robot, even when both endpoint probes passed.
    if transfer is not None and not transfer.get('both_endpoints_checked') and 3*done < 2*total:
        return
    need = ceil(max(used, quota * (elapsed / seconds)) * total / done) - quota
    if transfer is not None and need > 0:
        # Keep one correction trial for each remaining point, only within
        # this robot's existing share. Every donor retains at least a third.
        need += total - done
    if need <= 0:
        return
    donors = [row for name,row in budgets.items() if name != tool
              and not row['actual_kinematic_attempts'] and not row.get('lent_queries')]
    available = sum(2*row['allocated_fresh_queries']//3 for row in donors)
    if not available:
        return
    granted = min(available, need)
    remaining = granted
    capacity = available
    for row in donors:
        original = row['allocated_fresh_queries']
        share = 2*original//3
        if not share:
            continue
        amount = (remaining * share + capacity - 1)//capacity
        extra_s = row['allocated_wall_s'] * amount / original
        row['allocated_wall_s'] -= extra_s
        row['allocated_fresh_queries'] -= amount
        row['lent_queries'] = amount
        active['allocated_wall_s'] += extra_s
        active['allocated_fresh_queries'] += amount
        capacity -= share
        remaining -= amount
    active['nearby_share'] = dict(completed_points=done, total_points=total,
        used_queries=used, elapsed_s=elapsed, predicted_extra=need, borrowed_queries=granted,
        limiting_resource='time' if elapsed / seconds > used / quota else 'queries')
    if transfer is not None:
        active['nearby_share'].update(source='transferred_posture',
            both_endpoints_checked=bool(transfer.get('both_endpoints_checked')))


def reserve_entry_tail(budgets,tool,done,total,fraction,used,elapsed):
    """Only a confirmed entry prefix can borrow from untried outlets."""
    row=budgets[tool]
    if (fraction<2/3 or 3*done<2*total or 'entry_share' in row or 'nearby_share' in row):
        return
    reserve_nearby_follow(budgets,tool,done,total,used,elapsed)
    if 'nearby_share' in row:
        row['entry_share']=row.pop('nearby_share')


def lend_unused_queries(budgets, tool, done, total, used):
    """Finish a promising first sweep within this arm's existing allowance."""
    active = budgets[tool]
    if used < active['allocated_fresh_queries'] or done >= total or 3*done < 2*total or 'borrowed_queries' in active:
        return
    # Permit one repair probe alongside each remaining nominal pose.
    needed = 2*(total - done)
    # Keep at least half of every untried outlet's allocation. No extra
    # wall time, no transfers from any other robot or from checks in progress.
    donors = [row for k,row in budgets.items()
              if k != tool and not row['actual_kinematic_attempts'] and not row.get('lent_queries')]
    available = sum(row['allocated_fresh_queries']//2 for row in donors)
    if not available:
        return
    amount = min(needed, available)
    left = amount
    for row in donors:
        n = min(left, row['allocated_fresh_queries']//2)
        row['lent_queries'] = n
        row['allocated_fresh_queries'] -= n
        left -= n
    active['borrowed_queries'] = amount
    active['allocated_fresh_queries'] += amount


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--runtime',type=Path,required=True)
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--task-ids',nargs='+',required=True)
    ap.add_argument('--cpu-slot',type=int,default=2)
    ap.add_argument('--task-wall-s',type=float,default=180.)
    ap.add_argument('--maximum-queries-per-task',type=int,default=600)
    ap.add_argument('--resume-outputs',type=Path,nargs='*',default=[])
    ap.add_argument('--resume-observations-only',action='store_true',
        help='Reuse identical physical observations without prioritizing the previous candidate.')
    ap.add_argument('--wide-orientations',action='store_true')
    ap.add_argument('--translation-distance-bound',action='store_true')
    ap.add_argument('--max-modes-per-task',type=int,default=1,
        help='Stop after this many connected modes when connecting corridors; otherwise whole-process modes.')
    ap.add_argument('--connect-known-corridors',action='store_true')
    ap.add_argument('--follow-reference-orientation',action='store_true')
    ap.add_argument('--continuous-branch-count',type=int,choices=range(1,5),default=1)
    ap.add_argument('--entry-corridor-input',type=Path)
    ap.add_argument('--entry-relax-to-reference',action='store_true')
    ap.add_argument('--entry-point-only',action='store_true')
    ap.add_argument('--point-nullspace-repair',action='store_true')
    ap.add_argument('--point-branch-backtracking',action='store_true')
    ap.add_argument('--entry-angular-first',action='store_true',
        help='Compare available entry rotations before broadening the rail offsets.')
    args=ap.parse_args()
    return run_mode_generation(args)


def candidate_service_keys(robot,tool,seed,rails,roll,tilt,field,entry_rotation,branch,entry_u):
    """Use the existing anchored choice fields, without assigning a new cursor."""
    def values(row):return tuple(round(float(x),10)for x in row)
    entry=(robot,tool,values(seed))
    choice=(*entry,values(rails),round(float(roll),10),values(tilt),field,
        values(entry_rotation),int(branch),round(float(entry_u),10))
    return json.dumps(entry,separators=(',',':')),json.dumps(choice,separators=(',',':'))


def exact_choice_key(robot,tool,seed,rails,roll,tilt,field,entry_rotation,branch,entry_u):
    return json.dumps([robot,tool,list(map(float,seed)),list(map(float,rails)),float(roll),
        list(map(float,tilt)),field,list(map(float,entry_rotation)),int(branch),float(entry_u)],separators=(',',':'))


def qualified_current_proposal_keys(current_modes,task,profile_id):
    qualified=set()
    for mode in current_modes:
        component=mode.get('static_component',{})
        if (mode.get('task_id')==task and mode.get('target_profile_id')==profile_id
                and mode.get('body_self_verified')is True and mode.get('whole_process_reachable')is True
                and component.get('time_invariant_body_self_available')is True
                and(component.get('current_required_sampling_complete')is True
                    or component.get('original_25ms_spatial_resolution_sufficient')is True)):
            qualified.add((mode['robot_id'],mode['tool_symbol'],tuple(tuple(row)for row in mode['process']['q7'])))
    return qualified


def point_partial(attempt):
    return (attempt.get('failure')or{}).get('partial_point_follow')or attempt.get('point_proposal')or{}


def contact_resume_basis(failure,work):
    """A budget pause can retain the rejected point without a new observation."""
    observation=failure.get('observation')
    if observation is not None:
        return observation
    state=failure.get('point_search_state') or {}
    context=state.get('context') or {}
    if (failure.get('reason')!='search_budget_pending'
            or state.get('policy')!='unfinished_fixed_point_contact_repair/v1'
            or state.get('observation_id') is None
            or state.get('whole_state_accepted') is not False
            or state.get('validity_inherited') is not False
            or state.get('contact_revision_work')!=work
            or not context or context!=work['context']
            or context.get('source_u')!=failure.get('source_u')
            or state.get('q7')!=work['retained_q7']
            or state.get('physical_scene')!=context['physical_scene']):
        raise ValueError('Unbound contact search checkpoint')
    return state


def history_choice_key(attempt):
    return exact_choice_key(attempt['robot_id'],attempt['tool_symbol'],attempt['seed_q7'],
        attempt['rail_controls_m'],attempt['axial_roll_rad'],attempt['world_tilt_rotvec_rad'],
        attempt['entry_direction_field'],attempt['entry_world_rotation_offset_rad'],
        attempt['continuous_branch_rank'],attempt['entry_source_u'])


def complete_hard_entry(attempt):
    entry=attempt.get('entry_continuation')or{}
    return entry.get('hard_predecessor_method')=='valid_prefix_hard_step/v1'and entry.get('complete')is True


def point_workflow_key(attempt):
    if 'point_follow_seed_q7'not in attempt or 'point_follow_orientation_profile'not in attempt:return None
    if attempt.get('entry_search_domain')=='registered_axes':
        data=[history_choice_key(attempt),attempt['point_follow_seed_q7'],attempt['point_follow_orientation_profile']]
    elif (attempt.get('point_follow_from_learned_entry')is True
            and(attempt.get('entry_continuation')or{}).get('complete')is True):
        data=['verified_learned_entry_point_follow',history_choice_key(attempt),entry_binding(attempt['entry_continuation']),
            attempt['point_follow_seed_q7'],attempt['point_follow_orientation_profile']]
    elif (attempt.get('point_follow_from_hard_entry')is True and complete_hard_entry(attempt)
            and attempt['point_follow_seed_q7']==attempt['entry_continuation']['q7'][-1]):
        entry=attempt['entry_continuation']
        data=['verified_hard_entry_fixed_point_follow',history_choice_key(attempt),entry['profile_id'],
            entry['physical_scene'],entry['reference_revision'],attempt['point_follow_seed_q7'],attempt['point_follow_orientation_profile']]
        if entry['policy']==V2_POLICY:data.append(entry_binding(entry))
    else:return None
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def entry_has_follow_source(attempt):
    """A completed entry needs a local along workflow or an actual rebind pointer."""
    if not complete_hard_entry(attempt) or point_workflow_key(attempt) is not None:
        return True
    source=attempt.get('entry_continuation_source') or {}
    return all(k in source for k in ('output','process_modes_sha256','attempt_index','history_order'))


def remember_entry_feedback(task,attempt,failed,screened):
    """A failed start suggests another heading anywhere on this curve.

    Only a geometric observation at the very same entry consumes that probe.
    """
    failure=attempt.get('failure') or {}
    channel=(task,attempt.get('robot_id'),attempt.get('tool_symbol'))
    if (failure.get('reason') in ('point_follow_position','point_follow_body_or_self_clearance')
            and not point_partial(attempt).get('q7')):
        failed.add(channel)
    if any(t.get('kind')=='transverse_entry' and t.get('observation_id') is not None
           for t in failure.get('analytic_entry_initializations',[])):
        screened.add((*channel,attempt.get('entry_source_u')))


def parked_turn_key(selection,park):
    """One fallback heading per tool and entry point from the actual parked state."""
    if (selection.get('entry_search_domain')!='registered_axes' or selection.get('relative_seed')
            or selection.get('point_follow_seed_q7')!=list(park)):
        return None
    return selection['robot_id'],selection['tool_symbol'],selection['entry_source_u']


def entry_ik_key(task,scene,revision,selection,rails,options):
    """Bind a fresh registered-axis inverse solve to its full numerical inputs."""
    if selection.get('entry_search_domain')!='registered_axes' or selection.get('relative_seed'):return None
    workflow=point_workflow_key(selection)
    if workflow is None:return None
    data=[task,scene,revision,workflow,list(map(float,rails)),options]
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def closed_entry_ik(attempt):
    """Only a completed, geometry-free first-point miss closes this exact start."""
    failure=attempt.get('failure')or{}
    trials=failure.get('analytic_entry_initializations')or[]
    if (attempt.get('status')=='kinematic_failure' and failure.get('reason')=='point_follow_position'
            and failure.get('source_u')==attempt.get('entry_source_u') and not point_partial(attempt).get('q7')
            and not failure.get('point_search_state') and len(trials)==1
            and trials[0].get('kind')=='normal_ls' and trials[0].get('reason')=='point_follow_position'
            and trials[0].get('observation_id')is None and not trials[0].get('checked_node_observation_ids')):
        return attempt.get('entry_ik_key')


def completed_point_workflows(attempts,qualified):
    return {key for attempt in attempts if (key:=point_workflow_key(attempt))is not None
        and(attempt['robot_id'],attempt['tool_symbol'],tuple(tuple(q)for q in point_partial(attempt).get('q7',[])))in qualified}


def entry_binding(work):
    binding={key:work[key]for key in('policy','task_id','robot_id','tool_symbol','anchor_q7','profile_id',
        'physical_scene','source_initial_q7','source_initial_tool_symbol','reference_revision','entry_source_u',
        'origin_point_m','target_point_m','step_count','entry_soft_rotation_world','entry_soft_rail_m',
        'actual_initial_prefix_sampling_inherited','actual_initial_prefix_time_inherited')}
    if work['policy']==V2_POLICY:
        entry_path_targets(work)
        binding['air_entry_path']=work['air_entry_path']
    elif work['policy']!=V1_POLICY:raise ValueError('Unknown entry policy')
    return binding

def entry_next_identity(work):
    fractions=entry_path_targets(work)
    return dict(entry_binding=entry_binding(work),parent_fraction=work['fraction'][-1],parent_q7=work['q7'][-1],
        target_fraction=next(f for f in fractions if f>work['fraction'][-1]))
def entry_identity_key(identity):return json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False)


def run_mode_generation(args,*,workspace=None,reference_dataset=None,planner=None,
        source_factory=None,observation_callback=None,progress_callback=None,slot_context=None,
        point_contact_callback=None,mode_strategy=None,trajectory_model_factory=None):
    """Run the same finite entry-follow/recheck loop in research or the desktop.

    The desktop supplies its current Station CAD query. This function still
    owns dense acceptance, original-curve checks and verified short connectors.
    No injected query can mark a partial process or missing connector complete.
    """
    started=perf_counter();task_deadline=started+args.task_wall_s
    runtime=args.runtime;mirror=runtime/'mirror_v001'
    paper=mirror/'publication_workbench/20261121/conference_paper'
    if workspace is None:
        sys.path[:0]=[str(Path(__file__).resolve().parent),str(runtime/'registered_runtime_cost_aware_feedback_weights_v001/code'),
            str(runtime/'paper_cpu_torch'),str(paper/'code'),
            str(mirror/'publication_workbench/20261120/closed_loop_planning/code')]
        workspace=mirror/'outputs/最终整合版_20261120/desktop/package-resources/workspace'
    from curve_mode_planner import CurveModePlanner,ProposedCurveRoute,_tcp_axis_radii,_reference_samples
    from reference_curves import fingerprint
    if source_factory is None:
        from general_development_runner import source_builder
        from complete_process_sampling_gaps import query_body_scenarios
    if slot_context is None:
        from cpu_geometry_slots import CpuSlotLocks
        slot_context=CpuSlotLocks(runtime,args.cpu_slot)
    import numpy as np
    from scipy.spatial.transform import Rotation,Slerp
    packet=json.loads(args.input.read_text('utf-8'))
    requests={r['task_id']:r for r in packet['requests']}
    entry_packet=json.loads(args.entry_corridor_input.read_text('utf-8'))if args.entry_corridor_input else None
    entry_tasks={r['task_id']:r for r in entry_packet['tasks']}if entry_packet else {}
    entry_anchors={a['anchor_id']:a for a in entry_packet['anchors']}if entry_packet else {}
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    records=[];modes=[];entry_air_paths={};entry_work_states={};sources={};nominal_bodies={};observed={};sequence=0;fresh_queries=0;reused_queries=0
    pair_queries=dict(pair_distance=0,pair_contact=0)
    prior_observations={};prior_observation_sources={};preferred={};prior_failed_progress={};prior_services={}
    histories=[];preferred_sources={};ledger_sources={};prefix_candidates={};refinements={};failed_entry_progress={};attempted_hint_tasks=set()
    closed_svd_work={};closed_ordinary_work={};angular_retry_entries={};contact_history_sources={};closed_contact_work={}
    pending_point_frontiers={};pending_point_sources={}
    entry_hard_histories={};closed_entry_hard_steps=set();entry_feedback_histories=[];learned_entry_histories={};prior_geometric_outlets={};closed_learned_entries={}
    def same_point_follow_choice(attempt,robot,choice,entry):
        rails,roll,tilt,tool,seed,branch=choice
        _,entry_u,field,entry_rotation=entry
        return (attempt['robot_id']==robot and attempt['tool_symbol']==tool
            and attempt['seed_q7']==list(map(float,seed))
            and attempt['rail_controls_m']==list(map(float,rails))
            and attempt['axial_roll_rad']==float(roll)
            and attempt['world_tilt_rotvec_rad']==list(map(float,tilt))
            and attempt['entry_direction_field']==field
            and attempt['entry_world_rotation_offset_rad']==list(map(float,entry_rotation))
            and attempt['continuous_branch_rank']==int(branch)
            and attempt['entry_source_u']==float(entry_u))
    def failed_dense_edge_endpoint(attempt):
        failure=attempt.get('failure')or{};proposal=attempt.get('point_proposal')or{}
        if ('checked_samples'not in attempt or 'source_u'not in failure
                or failure.get('reason')=='search_budget_pending' or not proposal):return ()
        progress=proposal['source_u'];entry_u=proposal['entry_source_u'];failed_u=failure['source_u']
        edge=failure.get('joint_edge')
        if edge is not None and edge['source_progress_stalled']:
            j=edge['segment'];witness=failure['observation'];a,b=np.asarray(edge['q7'],float)
            if (edge['profile_id']!=packet['profile_id']or edge['physical_scene']!=witness['physical_scene']
                    or edge['robot_id']!=attempt['robot_id']or edge['tool_symbol']!=attempt['tool_symbol']
                    or witness['robot_id']!=edge['robot_id']or witness['tool_symbol']!=edge['tool_symbol']
                    or not 0.<edge['alpha']<1. or progress[j:j+2]!=edge['source_u']
                    or proposal['q7'][j:j+2]!=edge['q7']
                    or not np.array_equal(a+edge['alpha']*(b-a),np.asarray(witness['q7']))):return ()
            left,right=edge['source_u'];endpoint=right if right<=entry_u else left
            return ()if endpoint==entry_u else(endpoint,)
        for left,right in zip(progress,progress[1:]):
            if left<failed_u<right:
                # Entry traversal first decreases u, then increases it. Re-solve
                # this edge's later endpoint without moving its fixed entry.
                endpoint=left if right<=entry_u else right
                return ()if endpoint==entry_u else(endpoint,)
        return ()
    def point_failure_seed(attempt,task,*,target_source_u=None,local_source=None):
        failure=attempt.get('failure')or{};observation=failure.get('observation')or{}
        if ('source_u'not in failure or observation.get('valid')is not False
                or observation.get('q7')is None):return None
        if local_source is None:
            origin=preferred_sources[task]
            source=dict(output=origin['output'],process_modes_sha256=origin['process_modes_sha256'])
        else:source=dict(local_source)
        source['failure_observation_id']=observation['observation_id']
        if target_source_u is not None:
            source.update(actual_dense_source_u=failure['source_u'],joint_edge=failure['joint_edge'],
                role='actual_joint_edge_sample_as_point_search_initial_only')
        return dict(source_u=failure['source_u']if target_source_u is None else target_source_u,
            observation={k:observation[k]for k in('robot_id','tool_symbol','q7','valid','physical_scene','observation_id')},
            source=source,contact_revision_work=(attempt.get('_contact_revision_work')
                or(failure.get('point_search_state')or{}).get('contact_revision_work')
                or(failure.get('contact_guided_repair')or{}).get('contact_revision_work')))
    def entry_partial(attempt):return attempt.get('entry_continuation')or{}
    def learned_history_key(task,attempt):
        work=entry_partial(attempt)
        return(task,attempt['robot_id'],attempt['tool_symbol'],tuple(work['anchor_q7']),work['entry_source_u'],work['air_entry_path']['sha256'])
    def superseded_learned_entry(row):
        attempt=row['attempt'];work=entry_partial(attempt)
        if work.get('policy')!=V2_POLICY or work.get('complete')or point_partial(attempt).get('q7'):return False
        closed=closed_learned_entries.get(learned_history_key(work['task_id'],attempt))
        return closed is not None and row['history_order']<=closed
    def pending_valid_entry_edge(attempt):
        work=entry_partial(attempt);pending=work.get('pending_edge')or{};q=pending.get('q7')or[]
        if attempt.get('status')!='search_pending'or work.get('complete')or len(q)!=7:return False
        row=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*map(float,q)))
        return bool(row is not None and row['valid']is True and row['physical_scene']==work['physical_scene'])
    def retained_progress(attempt):
        nodes=point_partial(attempt);u=nodes.get('source_u',[]);entry=entry_partial(attempt)
        span=max(u)-min(u)if u else 0.;count=len(nodes.get('q7',[]));checked=attempt.get('checked_samples',0)
        points=dict(zip(map(float,u),nodes.get('q7',[])))
        if (entry.get('complete')is True and u and min(u)==0. and max(u)==1.
                and nodes.get('geometry_checked_nodes_only')is True
                and points.get(float(entry['entry_source_u']))==entry['q7'][-1]):
            return (6,span,count,len((attempt.get('trajectory_repair')or{}).get('state',{}).get('history',[])),checked,len(entry.get('q7',[])))
        if span>0. and count>1 and nodes.get('geometry_checked_nodes_only')is True:
            return (4.5,span,count,checked,(entry.get('fraction')or[0.])[-1],len(entry.get('q7',[])))
        if entry.get('policy')==V2_POLICY and (attempt.get('status')=='search_pending'or entry.get('complete')):
            return (5 if entry.get('complete')else 4,span,count,checked,entry['fraction'][-1],len(entry.get('q7',[])))
        if attempt.get('entry_search_domain')=='registered_axes':return (3,span,count,checked,0,0)
        qs=entry.get('q7',[])
        witness=(prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*map(float,qs[0])))if qs else None)
        if witness is not None and observed_entry_prefix(attempt,witness['physical_scene']):
            if entry.get('complete')is True:
                points=dict(zip(map(float,u),nodes.get('q7',[])))
                same_endpoint=np.array_equal(np.asarray(points.get(float(entry['entry_source_u']),[])),np.asarray(qs[-1]))
                return (2,span if same_endpoint else 0.,count if same_endpoint else 0,checked if same_endpoint else 0,
                    entry['fraction'][-1],len(qs))
            # A valid gun-off entry stage must reach its exact endpoint before
            # older unconnected along-curve point sets can take over again.
            return (1,entry['fraction'][-1],len(qs),0,0,0)
        return (0,span,count,checked,0,0)
    def observed_point_prefix(attempt,scene):
        partial=point_partial(attempt);qs=partial.get('q7')or[];us=partial.get('source_u')or[]
        if (not qs or len(qs)!=len(us)or partial.get('entry_source_u')not in us
                or partial.get('geometry_checked_nodes_only')is not True
                or np.asarray(qs).shape!=(len(us),7)or not np.isfinite(qs).all()
                or not np.isfinite(us).all()or np.any(np.diff(us)<=0)):
            return False
        for q in qs:
            row=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*map(float,q)))
            if row is None or row['physical_scene']!=scene or row['valid']is not True:return False
        return True
    def observed_entry_prefix(attempt,scene):
        entry=entry_partial(attempt);qs=entry.get('q7',[]);fractions=entry.get('fraction',[])
        if (entry.get('policy')not in(V1_POLICY,V2_POLICY)
                or (attempt.get('status')not in('search_pending','geometry_guided_failure')and entry.get('complete')is not True)
                or entry.get('profile_id')!=packet['profile_id']or entry.get('physical_scene')!=scene
                or entry.get('robot_id')!=attempt['robot_id']or entry.get('tool_symbol')!=attempt['tool_symbol']
                or not qs or len(qs)!=len(fractions)or fractions[0]!=0.
                or qs[0]!=entry.get('anchor_q7')or np.asarray(qs).shape!=(len(qs),7)
                or not np.isfinite(qs).all()or not np.isfinite(fractions).all()or np.any(np.diff(fractions)<=0)
                or min(fractions)<0. or max(fractions)>1.
                or (entry.get('complete')is True and fractions[-1]!=1.)
                or len(entry.get('edges',[]))!=len(qs)-1):return False
        if entry.get('policy')==V2_POLICY and fractions!=entry_path_targets(entry)[:len(fractions)]:return False
        for q in qs:
            row=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*map(float,q)))
            if row is None or row['physical_scene']!=scene or row['valid']is not True:return False
        return len(qs)>1 or entry.get('pending_edge')is not None
    def observed_work_prefix(attempt,scene):
        if attempt.get('entry_search_domain')!='registered_axes':
            return observed_point_prefix(attempt,scene)or observed_entry_prefix(attempt,scene)
        if observed_point_prefix(attempt,scene):return True
        state=(attempt.get('failure')or{}).get('point_search_state')or{};context=state.get('context')or{}
        q=state.get('q7')or[]
        row=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*q))if len(q)==7 else None
        # An invalid first-point search is resumable work, never a safe node.
        return (attempt.get('status')=='search_pending'and state.get('policy')=='unfinished_fixed_point_contact_repair/v1'
            and state.get('whole_state_accepted')is False and state.get('physical_scene')==scene
            and context.get('profile_id')==packet['profile_id']and context.get('physical_scene')==scene
            and context.get('robot_id')==attempt['robot_id']and context.get('tool_id')==attempt['tool_symbol']
            and context.get('source_u')==attempt['entry_source_u']
            and context.get('predecessor_q7')==attempt.get('point_follow_seed_q7')
            and row is not None and row['physical_scene']==scene and row['valid']is False)
    def free_entry_svd_work_key(attempt,state):
        work=state.get('entry_initialization_work')or{};workflow=point_workflow_key(attempt)
        if work.get('phase')!='free_entry_svd'or workflow is None:return None
        return json.dumps([workflow,state['context'],state['q7'],work['directions_q7'],work['recipe']],
            sort_keys=True,separators=(',',':'),allow_nan=False)
    def ordinary_work_key(attempt,work):
        workflow=point_workflow_key(attempt)
        if work is None or workflow is None:return None
        prefix=work['parent_prefix'];root=work['failure_state']
        return json.dumps([workflow,work['binding'],work['context'],prefix['source_u'],prefix['q7'],root['q7'],work['recipe']],
            sort_keys=True,separators=(',',':'),allow_nan=False)
    unique={}
    for path in args.resume_outputs:
        path=Path(path);data=(path/'process_modes.json').read_bytes()
        row=dict(path=path,mtime_ns=(path/'process_modes.json').stat().st_mtime_ns,
            process_modes_sha256=sha256(data).hexdigest(),data=json.loads(data))
        old=unique.get(row['process_modes_sha256'])
        if old is None or (row['mtime_ns'],str(path))>(old['mtime_ns'],str(old['path'])):
            unique[row['process_modes_sha256']]=row
    closed_starts=set()
    observed_turns={}
    failed_entries=set()
    screened_entries=set()
    for history in sorted(unique.values(),key=lambda row:(row['mtime_ns'],str(row['path']))):
        path=history['path'];previous=history['data']
        if previous['profile_id']!=packet['profile_id']:
            raise ValueError('Resume requires the same current rail profile')
        histories.append(dict(output=str(path),mtime_ns=history['mtime_ns'],process_modes_sha256=history['process_modes_sha256']))
        observation_file=path/'body_self_complete_observations.jsonl'
        if not observation_file.exists():observation_file=path/'body_self_observations.jsonl'
        history_observations={}
        for line in observation_file.read_text('utf-8').splitlines():
            row=json.loads(line);key=(row['robot_id'],row['tool_symbol'],*row['q7'])
            prior_observations[key]=row;history_observations[row['observation_id']]=row
            prior_observation_sources[key]=dict(output=str(path),observation_id=row['observation_id'],
                process_modes_sha256=history['process_modes_sha256'],observation_file=str(observation_file))
        contact_ids=set()
        for record in previous['records']:
            for attempt in record['attempts']:
                failure=attempt.get('failure')or{};state=failure.get('point_search_state')or{}
                for row in [failure.get('observation')or{},state]:
                    if row.get('observation_id')is not None:contact_ids.add(row['observation_id'])
                for step in(failure.get('contact_guided_repair')or{}).get('iterations',[]):
                    contact_ids.update(step[k]for k in('witness_observation_id','checked_observation_id')if step.get(k)is not None)
        contact_history_sources[(str(path),history['process_modes_sha256'])]=dict(data=previous,
            observations={k:v for k,v in history_observations.items()if k in contact_ids},observation_file=str(observation_file))
        for item in (() if getattr(args,'resume_observations_only',False) else previous['records']):
            task=item['task_id']
            if task not in args.task_ids:continue
            for allocation in item.get('target_budgets',[]):
                for outlet in allocation.get('outlet_budgets',[]):
                    if outlet['actual_fresh_queries']>0 and outlet['actual_kinematic_attempts']>0:
                        prior_geometric_outlets.setdefault((task,allocation['robot_id']),set()).add(outlet['tool_symbol'])
            # Each raw carries its cumulative ledger. The chronologically latest
            # ledger is independent of which older point prefix wins below.
            counts={kind:dict(item.get('prior_service_counts',{}).get(kind,{}))for kind in ('entries','choices')}
            for attempt_index,attempt in enumerate(item['attempts']):
                miss=closed_entry_ik(attempt)
                if miss:closed_starts.add(miss)
                failure=attempt.get('failure')or{}
                remember_entry_feedback(task,attempt,failed_entries,screened_entries)
                if attempt.get('try_facing_seed') and any(
                        t.get('kind')=='target_facing' and t.get('observation_id') is not None
                        for t in failure.get('analytic_entry_initializations',[])):
                    observed_turns.setdefault(task,set()).add(
                        (attempt['robot_id'],attempt['tool_symbol'],attempt['entry_source_u']))
                hint=requests[task].get('independent_point_seed');used=attempt.get('point_follow_seed_source')
                if (hint is not None and used is not None and attempt.get('robot_id')==hint['robot_id']
                        and attempt.get('tool_symbol')==hint['tool_symbol']and attempt.get('entry_source_u')==hint['entry_source_u']
                        and attempt.get('point_follow_seed_q7')==hint['q7']and used['q7']==hint['q7']
                        and used['entry_source_u']==hint['entry_source_u']and used['profile_id']==packet['profile_id']
                        and used['physical_scene']==hint['physical_scene']and used['source_task_reference']==hint['source_task_reference']):
                    attempted_hint_tasks.add(task)
                if 'entry_source_u'not in attempt:continue
                keys=candidate_service_keys(attempt['robot_id'],attempt['tool_symbol'],attempt['seed_q7'],
                    attempt['rail_controls_m'],attempt['axial_roll_rad'],attempt['world_tilt_rotvec_rad'],
                    attempt['entry_direction_field'],attempt['entry_world_rotation_offset_rad'],
                    attempt['continuous_branch_rank'],attempt['entry_source_u'])
                for kind,key in zip(('entries','choices'),keys):counts[kind][key]=counts[kind].get(key,0)+1
                failure=attempt.get('failure')or{}
                contact=failure.get('contact_guided_repair')or{};contact_work=contact.get('contact_revision_work')
                if contact_work is not None and contact_work.get('terminal_status')is not None:
                    closed_contact_work.setdefault(task,set()).update((row['output'],row['process_modes_sha256'],row['attempt_index'])
                        for row in contact_work['source_lineage'])
                witness=failure.get('observation')or{};wq=witness.get('q7')or[]
                actual=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*wq))if len(wq)==7 else None
                for terminal in attempt.get('ordinary_branch_terminals',[]):
                    work=terminal['ordinary_branch_work'];key=ordinary_work_key(attempt,work)
                    prefix=work['parent_prefix'];context=work['context'];root=work['failure_state']
                    parents=[prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*q))for q in prefix['q7']]
                    terminal_ref=terminal['actual_terminal_observation'];actual_terminal=(history_observations.get(terminal_ref['observation_id'])
                        if terminal_ref is not None and terminal_ref['observation_file']==str(observation_file)else None)
                    complete=(terminal['reason']=='finite_ordinary_batches_exhausted'
                        and all(b['next_index']==len(b['seeds_q7'])and b['pending_projection']is None for b in work['batches'])
                        or terminal['reason']=='projection_trial_limit_exhausted'and work['progress']['projection_trials']>=96
                        or terminal['reason']=='failed_sample_whole_state_valid'and actual_terminal is not None and actual_terminal['valid']is True)
                    if (key is not None and complete and parents and all(p is not None and p['valid']is True for p in parents)
                            and context['profile_id']==packet['profile_id']
                            and context['task_id']==task and context['exact_point_follow_choice']==history_choice_key(attempt)
                            and context['physical_scene']==work['binding']['point_context']['physical_scene']
                            and all(p['physical_scene']==context['physical_scene']for p in parents)
                            and(terminal_ref is None or actual_terminal is not None
                                and actual_terminal['q7']==terminal_ref['q7']and actual_terminal['physical_scene']==context['physical_scene']
                                and actual_terminal['robot_id']==attempt['robot_id']and actual_terminal['tool_symbol']==attempt['tool_symbol'])
                            and len(prefix['q7'])==len(prefix['source_u'])and work['failed_source_u']==context['source_u']
                            and dict(zip(prefix['source_u'],prefix['q7'])).get(work['predecessor_source_u'])==context['predecessor_q7']
                            and context['robot_id']==attempt['robot_id']and context['tool_id']==attempt['tool_symbol']):
                        closed_ordinary_work.setdefault(task,{})[key]=dict(terminal=terminal,
                            source_reference=dict(output=str(path),process_modes_sha256=history['process_modes_sha256'],observation_file=str(observation_file)),
                            workflow=point_workflow_key(attempt),history_order=(history['mtime_ns'],str(path),attempt_index))
                terminal=failure.get('free_entry_svd_terminal')
                if terminal is not None and terminal['reason']in(
                        'all_16_projection_trials_completed','projection_trial_limit_exhausted'):
                    key=free_entry_svd_work_key(attempt,terminal)
                    if (key is not None and terminal['q7']==wq and terminal['whole_state_accepted']is False
                            and terminal['observation_id']==witness.get('observation_id')and witness.get('valid')is False
                            and actual is not None and actual['valid']is False
                            and terminal['physical_scene']==actual['physical_scene']
                            and terminal['context']['profile_id']==packet['profile_id']
                            and terminal['context']['physical_scene']==actual['physical_scene']):
                        closed_svd_work.setdefault(task,{})[key]=(history['mtime_ns'],str(path),attempt_index)
                        if (not point_partial(attempt).get('q7')and not any(attempt['entry_world_rotation_offset_rad'])
                                and not any(attempt['world_tilt_rotvec_rad'])):
                            angular_retry_entries.setdefault(task,set()).add(keys[0])
                if (attempt.get('entry_search_domain')=='registered_axes'and attempt.get('status')=='geometry_guided_failure'
                        and not point_partial(attempt).get('q7')and failure.get('source_u')==attempt['entry_source_u']
                        and witness.get('valid')is False and witness.get('observation_id')is not None
                        and witness.get('robot_id')==attempt['robot_id']and witness.get('tool_symbol')==attempt['tool_symbol']
                        and actual is not None and actual.get('valid')is False
                        and actual['physical_scene']==witness.get('physical_scene')):
                    group=(attempt['robot_id'],attempt['tool_symbol'],actual['physical_scene'])
                    failed_entry_progress.setdefault(task,{}).setdefault(group,set()).add(float(attempt['entry_source_u']))
                # Restore only this exact choice's saved required points and
                # actual dense or finite point-refinement feedback.
                required_progress=list(attempt.get('refinement_source_u',[]))
                if 'checked_samples'in attempt and 'source_u'in failure:required_progress.append(failure['source_u'])
                if attempt.get('status')in('geometry_guided_failure','search_pending')and failure.get('point_refinement'):
                    required_progress.append(failure['point_refinement']['source_u'])
                if required_progress:
                    key=exact_choice_key(attempt['robot_id'],attempt['tool_symbol'],attempt['seed_q7'],
                        attempt['rail_controls_m'],attempt['axial_roll_rad'],attempt['world_tilt_rotvec_rad'],
                        attempt['entry_direction_field'],attempt['entry_world_rotation_offset_rad'],
                        attempt['continuous_branch_rank'],attempt['entry_source_u'])
                    values=refinements.setdefault(task,{}).setdefault(key,[])
                    for progress in required_progress:
                        if progress not in values:values.append(progress)
                entry=entry_partial(attempt)
                if (entry.get('edges')and(not entry.get('complete')or complete_hard_entry(attempt)or entry.get('policy')==V2_POLICY)and entry['fraction'][-1]>0.
                        and attempt['seed_q7']==entry['anchor_q7']
                        and observed_entry_prefix(attempt,entry['physical_scene'])):
                    identity=entry_identity_key(entry_binding(entry));order=(history['mtime_ns'],str(path),attempt_index)
                    row=dict(attempt=attempt,work=entry,history_order=order,output=str(path),
                        process_modes_sha256=history['process_modes_sha256'],
                        source=dict(output=str(path),process_modes_sha256=history['process_modes_sha256'],
                            attempt_index=attempt_index,observation_file=str(observation_file),history_order=list(order)))
                    if entry['policy']==V1_POLICY:entry_feedback_histories.append(row)
                    else:
                        key=learned_history_key(task,attempt)
                        learned_entry_histories[key]=row
                        if not entry['complete']and attempt['status']=='geometry_guided_failure'and failure.get('entry_phase')is True:
                            closed_learned_entries[key]=order
                            entry_feedback_histories.append(row)
                    previous_entry=entry_hard_histories.get(identity)
                    if entry_has_follow_source(attempt) and (previous_entry is None or
                            (entry['fraction'][-1],order)>(previous_entry['work']['fraction'][-1],previous_entry['history_order'])):
                        entry_hard_histories[identity]=row
                    step=entry.get('hard_predecessor_step')
                    if (entry.get('hard_predecessor_method')=='valid_prefix_hard_step/v1'and step is not None
                            and step['identity']['entry_binding']==entry_binding(entry)
                            and step['phase']=='done'and(not step['whole_state_accepted']or step.get('dense_status')=='geometry_guided_failure')
                            and(step.get('status')not in('actual_limiting_pair_unavailable','nonlinear_point_tolerance_not_met')
                                or(step.get('point_projection_recovery')or{}).get('phase')=='failed'
                                or step.get('dense_status')=='geometry_guided_failure')):
                        closed_entry_hard_steps.add(entry_identity_key(step['identity']))
                if (point_partial(attempt).get('q7')or entry_partial(attempt).get('q7')or
                        (attempt.get('entry_search_domain')=='registered_axes'and failure.get('point_search_state'))):
                    prefix_candidates.setdefault(task,[]).append(dict(attempt=attempt,output=str(path),
                        mtime_ns=history['mtime_ns'],process_modes_sha256=history['process_modes_sha256'],
                        history_order=(history['mtime_ns'],str(path),attempt_index)))
            prior_services[task]=counts
            ledger_sources[task]=dict(output=str(path),process_modes_sha256=history['process_modes_sha256'],
                entry_search_domain=item.get('entry_search_domain',ledger_sources.get(task,{}).get('entry_search_domain','local_seed_neighborhood')),
                total_services={kind:sum(values.values())for kind,values in counts.items()})
            memory=prior_failed_progress.setdefault(task,[])
            for u in item.get('failed_progress_memory',[]):
                if u not in memory:memory.append(u)
    def recover_contact_work(task,chosen):
        """Recover only the selected typed lineage; no missing counter grants a new allowance."""
        attempt=chosen['attempt'];failure=attempt.get('failure')or{};state=failure.get('point_search_state')or{}
        contact=failure.get('contact_guided_repair')or{}
        work=state.get('contact_revision_work')or contact.get('contact_revision_work')
        source=dict(output=chosen['output'],process_modes_sha256=chosen['process_modes_sha256'],attempt_index=chosen['history_order'][2])
        if(state.get('entry_initialization_work')or{}).get('phase')=='free_entry_svd':return None
        if work is not None:
            work=json.loads(json.dumps(work))
            witness=contact_resume_basis(failure,work)
            if (work['workflow_key']!=point_workflow_key(attempt)or work['retained_q7']!=witness['q7']
                    or work['context']['physical_scene']!=witness['physical_scene']
                    or work['context']['profile_id']!=packet['profile_id']
                    or work['context']['exact_point_follow_choice']!=history_choice_key(attempt)):
                raise ValueError('Saved contact work differs from its actual selected history')
            work['source_lineage'].append(dict(source,role='actual_serialized_contact_work'))
            return work
        if state.get('contact_status')not in('search_budget_pending','contact_diagnostic_budget_pending'):
            return None
        context=state['context'];workflow=point_workflow_key(attempt);count=0;lineage=[];last=None;improvement=None
        if (not contact.get('iterations')and state.get('initialization')=='observed_analytic_entry_screen_current_context'
                and(state.get('entry_initialization_work')or{}).get('phase')in('screen','contact')):
            return dict(context=context,workflow_key=workflow,completed_revisions_lower_bound=0,count_is_exact=True,
                origin='actual_observed_screen_before_first_contact',source_lineage=[source],last_completed_revision=None,
                accepted_improvement=None,pending_merit_trial=None,retained_q7=state['q7'],
                retained_trust_scale=state.get('contact_trust_scale',1.),retained_feedback=None)
        pending=None;retained_feedback=None;visited=set();current=attempt;exact=False;boundary=None
        while True:
            key=(source['output'],source['process_modes_sha256'])
            history=contact_history_sources[key];raw=history['data'];observations=history['observations']
            record=next(r for r in raw['records']if r['task_id']==task)
            index=next(i for i,a in enumerate(record['attempts'])if a is current)
            identity=(*key,index)
            if identity in visited:raise ValueError('Contact history preferred lineage is cyclic')
            visited.add(identity)
            failure=current['failure'];typed=failure['point_search_state'];repair=failure['contact_guided_repair']
            retained=observations[typed['observation_id']]
            if(retained['q7']!=typed['q7']or retained['valid']is not False
                    or retained['robot_id']!=current['robot_id']or retained['tool_symbol']!=current['tool_symbol']
                    or retained['physical_scene']!=context['physical_scene']):
                raise ValueError('Contact typed basis has no matching actual observation')
            if point_workflow_key(current)!=workflow or typed['context']!=context:
                raise ValueError('Selected contact lineage changes its exact workflow/context')
            steps=repair['iterations'];basis=None;trust=repair['initial_trust_scale'];local_count=0;local_last=None;local_improved=None
            origin=dict(source,observation_file=history['observation_file'],attempt_index=index)
            for i,step in enumerate(steps):
                witness=observations[step['witness_observation_id']]
                if basis is None:basis=witness['q7'];initial_q=list(basis)
                if (witness['q7']!=basis or step['trust_scale']!=trust or witness['valid']is not False
                        or witness['robot_id']!=current['robot_id']or witness['tool_symbol']!=current['tool_symbol']
                        or witness['physical_scene']!=context['physical_scene']):
                    raise ValueError('Contact decisions do not continue their recorded q/trust')
                checked=observations.get(step.get('checked_observation_id'));actual_source=dict(origin,iteration_index=i)
                if checked is not None and(checked['robot_id']!=current['robot_id']
                        or checked['tool_symbol']!=current['tool_symbol']or checked['physical_scene']!=context['physical_scene']):
                    raise ValueError('Checked contact candidate belongs to a different physical mode')
                complete=checked is not None and(checked['valid']is True or
                    step.get('candidate_limiting_pair_merit_complete')is True and
                    (step['search_step_accepted']or 'trust_scale_after_rejection'in step))
                if complete:
                    local_count+=1
                    local_last=dict(source=actual_source,hard_phase_I_status=step['phase_I']['status'],
                        whole_state_valid=bool(checked['valid']),search_step_accepted=bool(step['search_step_accepted']),
                        actual_checked=dict(observation_file=history['observation_file'],observation_id=checked['observation_id'],
                            q7=checked['q7'],physical_scene=checked['physical_scene']),
                        reference_limiting_pair_violation_m=step.get('reference_limiting_pair_violation_m'),
                        candidate_limiting_pair_violation_m=step.get('candidate_limiting_pair_violation_m'),
                        candidate_limiting_pair_merit_complete=step.get('candidate_limiting_pair_merit_complete'))
                    if step['search_step_accepted']:
                        basis=checked['q7']
                        if checked['valid']is False:local_improved=local_last
                    else:trust=step['trust_scale_after_rejection']
                elif checked is not None:
                    if i!=len(steps)-1:raise ValueError('Unfinished actual contact trial is not the last revision')
                    if pending is None and basis==state['q7']and trust==state['contact_trust_scale']:
                        pending=dict(source=actual_source,hard_phase_I_status=step['phase_I']['status'],basis_q7=list(basis),
                            basis_trust_scale=trust,basis_feedback=step['feedback'],q7=checked['q7'],
                            position_error_m=step['projected_position_error_m'],actual_checked=dict(
                                observation_file=history['observation_file'],observation_id=checked['observation_id'],
                                q7=checked['q7'],physical_scene=checked['physical_scene']))
                if (retained_feedback is None and step.get('feedback',{}).get('status')=='ready'
                        and step['feedback']['actual_limiting_pair_merit_complete']and witness['q7']==state['q7']):
                    retained_feedback=step['feedback']
            if basis is None:
                # This real header records zero decisions in this raw, not a new sixteen-step allowance.
                basis=retained['q7'];initial_q=list(basis)
            if basis!=typed['q7']or trust!=typed['contact_trust_scale']:
                raise ValueError('Contact history terminal q/trust differs from its typed state')
            count+=local_count;lineage.append(dict(origin,completed_revisions=local_count,
                initial_q7=initial_q,initial_trust_scale=repair['initial_trust_scale'],retained_q7=basis,retained_trust_scale=trust))
            if last is None:last=local_last
            if improvement is None:improvement=local_improved
            if (not repair['resumed_invalid_search_state']or any(row['kind']=='contact_after_screen'
                    for row in failure.get('analytic_entry_initializations',[]))):
                exact=True;boundary=dict(origin,reason='actual_new_inverse_solution_or_contact_after_screen');break
            prior=raw['resume_history']['preferred_by_task'].get(task)
            previous=contact_history_sources.get((prior['output'],prior['process_modes_sha256']))if prior is not None else None
            matches=[]
            if previous is not None:
                old_record=next(r for r in previous['data']['records']if r['task_id']==task)
                for old in old_record['attempts']:
                    old_state=(old.get('failure')or{}).get('point_search_state')or{}
                    if(point_workflow_key(old)==workflow and old_state.get('context')==context
                            and old_state.get('q7')==initial_q and old_state.get('contact_trust_scale')==repair['initial_trust_scale']):matches.append(old)
            if matches:source=dict(output=prior['output'],process_modes_sha256=prior['process_modes_sha256']);current=matches[-1];continue
            if previous is not None:
                new_context=[old for old in old_record['attempts']if point_workflow_key(old)==workflow
                    and((old.get('failure')or{}).get('point_search_state')or{}).get('q7')==initial_q
                    and((old.get('failure')or{}).get('point_search_state')or{}).get('context')not in(None,context)]
                if len(new_context)==1:
                    exact=True;boundary=dict(origin,preferred_source=prior,reason='actual_different_prior_point_context');break
            boundary=dict(origin,preferred_source=prior,reason='no_contiguous_same_context_q_trust_predecessor')
            if count<16:raise ValueError('Contact history has fewer than sixteen proven decisions and no proven new-context start')
            break
        return dict(context=context,workflow_key=workflow,completed_revisions_lower_bound=count,count_is_exact=exact,origin='actual_preferred_history_lineage',
            source_lineage=lineage,history_boundary=boundary,last_completed_revision=last,accepted_improvement=improvement,
            pending_merit_trial=pending,retained_q7=state['q7'],retained_trust_scale=state['contact_trust_scale'],retained_feedback=retained_feedback)
    for task,candidates in prefix_candidates.items():
        if entry_packet and task in entry_tasks:
            eligible={row['robot_id']for row in entry_tasks[task]['entry_candidates']}
            candidates=[row for row in candidates if row['attempt']['robot_id']in eligible]
        if ledger_sources.get(task,{}).get('entry_search_domain')=='registered_axes':
            candidates=[row for row in candidates if row['attempt'].get('entry_search_domain')=='registered_axes'
                or entry_partial(row['attempt']).get('policy')==V2_POLICY]
        valid=[]
        for candidate in candidates:
            attempt=candidate['attempt'];search=(attempt.get('failure')or{}).get('point_search_state')or{}
            qs=point_partial(attempt).get('q7')or entry_partial(attempt).get('q7')or[search['q7']]
            q=qs[0]
            witness=prior_observations.get((attempt['robot_id'],attempt['tool_symbol'],*map(float,q)))
            if witness is not None and observed_work_prefix(attempt,witness['physical_scene']):
                key=free_entry_svd_work_key(attempt,search)
                closed=closed_svd_work.get(task,{}).get(key)
                ordinary=closed_ordinary_work.get(task,{}).get(ordinary_work_key(attempt,point_partial(attempt).get('ordinary_branch_work')))
                contact_identity=(candidate['output'],candidate['process_modes_sha256'],candidate['history_order'][2])
                if(search.get('contact_status')in('search_budget_pending','contact_diagnostic_budget_pending')
                        and free_entry_svd_work_key(attempt,search)is None
                        and contact_identity in closed_contact_work.get(task,set())):continue
                if ((closed is None or candidate['history_order']>=closed)and
                        (ordinary is None or candidate['history_order']>=ordinary['history_order'])):valid.append(candidate)
        valid=[row for row in valid if not superseded_learned_entry(row)]
        qualified=qualified_current_proposal_keys(requests[task]['current_process_modes'],task,packet['profile_id'])
        completed_work=completed_point_workflows([row['attempt']for row in valid],qualified)
        # Completed work stays as positive evidence, not as a pending revision.
        valid=[row for row in valid if point_workflow_key(row['attempt'])not in completed_work]
        if not valid:continue
        # Preserve unfinished first-point work for each physical execution option.
        # The strongest task-wide prefix remains separate; it must not erase a
        # different outlet's finite contact or analytic-screen transaction.
        frontier_groups={}
        for row in valid:
            attempt=row['attempt'];failure=attempt.get('failure')or{}
            state=failure.get('point_search_state')or{}
            if(attempt.get('entry_search_domain')=='registered_axes'
                    and attempt['status']=='search_pending'and state
                    and not point_partial(attempt).get('q7')and not entry_partial(attempt)
                    and state['context']['source_u']==attempt['entry_source_u']):
                frontier_groups.setdefault((attempt['robot_id'],attempt['tool_symbol']),[]).append(row)
        for option,rows in frontier_groups.items():
            if any((row['attempt']['robot_id'],row['attempt']['tool_symbol'])==option
                    and len(point_partial(row['attempt']).get('q7',[]))>1 for row in valid):continue
            def unfinished_work(row):
                state=row['attempt']['failure']['point_search_state']
                contact=state.get('contact_revision_work')or{}
                free=state.get('entry_initialization_work')or{}
                return (int(free.get('phase')=='free_entry_svd'),int(contact.get('completed_revisions_lower_bound',0)),
                    int(free.get('projection_trials',0)),int(free.get('next_index',0)),row['history_order'])
            owners=[]
            for priority,owner in enumerate(sorted(rows,key=unfinished_work,reverse=True)):
                source=dict(output=owner['output'],process_modes_sha256=owner['process_modes_sha256'],
                    attempt_index=owner['history_order'][2],observation_file=contact_history_sources[
                        (owner['output'],owner['process_modes_sha256'])]['observation_file'])
                owners.append(dict(owner,source=source))
                pending_point_sources.setdefault(task,[]).append(dict(robot_id=option[0],tool_symbol=option[1],
                    priority=priority,source=source,unfinished_work=unfinished_work(owner)[:3],invalid_state_is_not_safe_node=True))
            pending_point_frontiers.setdefault(task,{})[option]=owners
        chosen=max(valid,key=lambda row:(retained_progress(row['attempt']),row['history_order']))
        # Keep the chosen mode, but continue work for its current dense witnesses.
        chosen_key=history_choice_key(chosen['attempt'])
        current_refinements=set(refinements.get(task,{}).get(chosen_key,[]))
        if current_refinements:
            current_work=[row for row in valid if history_choice_key(row['attempt'])==chosen_key
                and current_refinements.issubset(row['attempt'].get('refinement_source_u',[]))]
            if current_work:chosen=max(current_work,key=lambda row:(retained_progress(row['attempt']),row['history_order']))
        # A real branch revision may temporarily have fewer safe nodes than its parent.
        workflow=point_workflow_key(chosen['attempt'])
        if workflow is not None:
            feedback=[row for row in valid if point_workflow_key(row['attempt'])==workflow
                and((row['attempt'].get('failure')or{}).get('point_refinement')or
                    ('checked_samples'in row['attempt']and'source_u'in(row['attempt'].get('failure')or{})
                        and(row['attempt'].get('failure')or{}).get('reason')!='search_budget_pending'))]
            latest_feedback=max(feedback,key=lambda row:row['history_order'])if feedback else None
            if latest_feedback is not None and latest_feedback['history_order']>chosen['history_order']:
                chosen=latest_feedback
            open_work=[row for row in valid if point_workflow_key(row['attempt'])==workflow
                and(latest_feedback is None or row['history_order']>=latest_feedback['history_order'])
                and row['attempt'].get('status')=='search_pending'
                and(row['attempt'].get('failure')or{}).get('reason')=='search_budget_pending']
            if open_work:chosen=max(open_work,key=lambda row:row['history_order'])
        preferred[task]=json.loads(json.dumps(chosen['attempt']))
        contact_work=recover_contact_work(task,chosen)
        if contact_work is not None:
            preferred[task]['_contact_revision_work']=contact_work
            if(preferred[task].get('failure')or{}).get('point_search_state')is not None:
                preferred[task]['failure']['point_search_state']['contact_revision_work']=contact_work
        preferred[task]['_closed_ordinary_branch_work']=[dict(row['terminal'],history_source=row['source_reference'])
            for row in closed_ordinary_work.get(task,{}).values()if row['workflow']==workflow]
        if workflow is not None:
            point_work=[row for row in valid if point_workflow_key(row['attempt'])==workflow
                and point_partial(row['attempt']).get('q7')]
            if point_work:
                donor=max(point_work,key=lambda row:(retained_progress(row['attempt']),row['history_order']))
                partial=point_partial(donor['attempt']);origin=donor['attempt']
                preferred[task]['_resume_point_candidates']=dict(partial,historical_node_sources=[
                    dict(source_u=u,q7=q,**prior_observation_sources[(origin['robot_id'],origin['tool_symbol'],*q)])
                    for u,q in zip(partial['source_u'],partial['q7'])])
        preferred_sources[task]=dict(output=chosen['output'],process_modes_sha256=chosen['process_modes_sha256'],
            robot_id=chosen['attempt']['robot_id'],tool_symbol=chosen['attempt']['tool_symbol'],
            point_progress=retained_progress(chosen['attempt']),point_nodes_only=bool(point_partial(chosen['attempt']).get('q7')),
            dense_acceptance_inherited=False,
            entry_work_state_retained=bool(entry_partial(chosen['attempt'])),
            entry_edges_reobserved_before_current_acceptance=chosen['attempt'].get('entry_search_domain')!='registered_axes')
    history_selection=dict(histories=histories,preferred_by_task=preferred_sources,latest_service_ledger_by_task=ledger_sources,
        pending_point_frontiers_by_option=pending_point_sources)
    stream=(out/'body_self_observations.jsonl').open('w',encoding='utf-8')
    events=(out/'events.jsonl').open('w',encoding='utf-8')
    def event(stage,**values):
        data=dict(stage=stage,pid=os.getpid(),elapsed_s=perf_counter()-started,**values)
        line=json.dumps(data,ensure_ascii=False);events.write(line+'\n');events.flush()
        if progress_callback is None:print(line,flush=True)
        else:progress_callback(data)
    def account_pair_query(kind):
        nonlocal fresh_queries
        pair_queries[kind]+=1;fresh_queries+=1
    def save():
        data=dict(schema='current_generated_whole_process_modes/v1',profile_id=packet['profile_id'],
            **({'parent_candidate_request_id':packet['candidate_request_id']}if 'candidate_request_id'in packet else
               {'parent_assignment_id':packet['assignment_id']}),records=records,modes=modes,
            air_prefixes=list(entry_air_paths.values()),
            full_process_passed=len(modes),
            initial_component_connected_modes=sum(bool(m.get('initial_component_connection_available'))for m in modes),
            fresh_body_self_queries=fresh_queries-sum(pair_queries.values()),fresh_geometry_queries=fresh_queries,
            actual_pair_diagnostic_queries=dict(pair_queries),
            reused_source_state_observations=reused_queries,recorded_state_observations=sequence,wall_s=perf_counter()-started,
            search_options=dict(wide_orientations=args.wide_orientations,
                translation_distance_bound=args.translation_distance_bound,per_task_wall_s=args.task_wall_s,
                maximum_fresh_queries_per_task=args.maximum_queries_per_task,
                max_modes_per_task=args.max_modes_per_task,connect_known_corridors=args.connect_known_corridors,
                mode_cap_scope='initial_component_connected'if args.connect_known_corridors else'body_self_whole_process',
                follow_reference_orientation=args.follow_reference_orientation,
                continuous_branch_count=args.continuous_branch_count,
                entry_corridor_input=None if args.entry_corridor_input is None else str(args.entry_corridor_input),
                entry_relax_to_reference=args.entry_relax_to_reference,
                entry_point_only=args.entry_point_only,
                point_nullspace_repair=args.point_nullspace_repair,
                point_branch_backtracking=args.point_branch_backtracking,
                entry_angular_first=getattr(args,'entry_angular_first',False),
                resume_outputs=[str(path)for path in args.resume_outputs]),
            resume_history=history_selection,
            resume_observations_only=getattr(args,'resume_observations_only',False),
            source_points_unchanged=True,partial_beads_accepted=False,physical_execution_authorized=False,
            joint_verified=False,accepted=False)
        temp=out/'process_modes.partial.json';temp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),'utf-8')
        temp.replace(out/'process_modes.json')
    with slot_context:
        event('started',cpu_slot=args.cpu_slot,task_ids=args.task_ids)
        event('resume_history_selected',**history_selection)
        planner=planner or CurveModePlanner(workspace,reference_dataset or paper/'data/reference_curves.json',heldout_task_ids=())
        for rid,robot in packet['profile']['robots'].items():
            planner.generator.config['rail_bounds_m'][rid]=robot['fixed_rail_interval_m']
        builder=(source_builder(workspace,runtime/'overlay_server_cache_v001/exact_subset_body_adapter.py',
            started,max(900.,args.task_wall_s*len(args.task_ids)+600.),event=event,profile='body9',maximum_body_cache_triangles=6000000)
            if source_factory is None else None)
        def source_for(rid,tool,bounds):
            key=rid,tool
            if key not in sources:
                if source_factory is not None:
                    sources[key]=source_factory(rid,tool,bounds)
                    return sources[key]
                source=builder(rid,tool)
                source.arm=replace(source.arm,rail_bounds=tuple(bounds));source.base.arm=source.arm
                if args.translation_distance_bound:
                    source.caps=dict(source.caps,body=.0012,self=.0012)
                    source.body=type(source.body)(source.geometry_module,source.geometry,.0012,builder.cache)
                    nominal_bodies[key]=type(source.body)(source.geometry_module,source.geometry,.0022,builder.cache)
                source.limits=source.limits.copy();source.limits[0]=bounds;sources[key]=source
            return sources[key]
        def reconnect_entry_anchor(work,attempt,history_source):
            """Resolve an actual path-interior state, without declaring new CAD acceptance."""
            from retained_air_graph import RetainedAirGraph
            rid=work['robot_id'];robot=packet['profile']['robots'][rid]
            paths=[a['initial_air_path']for a in entry_anchors.values()if a['robot_id']==rid
                and work['anchor_q7']in a['initial_air_path']['q7']
                and a['initial_air_path']['q7'][0]==robot['initial_q7']]
            if not paths:return None
            graph=RetainedAirGraph([edge for path in paths for edge in path['static_components'][0]['source_slices']])
            retained=graph.connect(dict(bridge_id=attempt['entry_anchor_id'],robot_id=rid,source_task_id='@initial',
                target_task_id='@mode_seed',source_q7=robot['initial_q7'],target_q7=work['anchor_q7'],
                source_tool_symbol=robot['source_initial_tool_symbol'],target_tool_symbol=attempt['entry_anchor_tool_symbol']))
            if retained is None:return None
            arm=planner.generator.arm(rid,attempt['entry_anchor_tool_symbol'])
            return dict(anchor_id=attempt['entry_anchor_id'],robot_id=rid,tool_symbol=attempt['entry_anchor_tool_symbol'],
                q7=work['anchor_q7'],tool_rotation_world=arm.tool(work['anchor_q7'])[:3,:3].tolist(),
                initial_air_path=retained,current_static_sampling_complete=False,
                exact_anchor_reconnected_from_current_paths=True,source_history=history_source)
        def observe(source,q):
            nonlocal sequence,fresh_queries,reused_queries
            key=(source.robot_id,source.tool_id,*map(float,q))
            if key in observed:return observed[key]
            if not np.all((q>=source.limits[:,0])&(q<=source.limits[:,1])):
                return dict(valid=False,reason='current_independent_rail_or_joint_limit',q7=q.tolist())
            previous=prior_observations.get(key)
            if previous and previous['physical_scene']==source.context.scene_hash:
                sequence+=1;reused_queries+=1
                row=dict(previous,observation_id=sequence,reused_from=prior_observation_sources[key],fresh_geometry_query=False)
                observed[key]=row;stream.write(json.dumps(row,separators=(',',':'))+'\n');stream.flush()
                return row
            if observation_callback is None:
                pose=source.geometry.pose(source.arm,q)
                own=source.geometry.self_clearance(pose,cap_m=source.caps['self'])
                bodies=query_body_scenarios(source,q,pose,nominal_bodies.get((source.robot_id,source.tool_id)))
                own_distance,own_pair=own.distance_m,own.pair
            else:
                answer=observation_callback(source,q)
                bodies=answer['body_scenarios'];own_distance=answer['self_clearance_m'];own_pair=answer.get('self_pair')
            if len(bodies)!=3 or {r.get('shift_m')for r in bodies}!={-.001,0.,.001}:
                raise ValueError('Body verification requires all three actual displacement scenarios')
            if not np.isfinite(own_distance) or not all(np.isfinite(r['clearance_m'])for r in bodies):
                raise ValueError('Finite body/self clearance bounds are required')
            sequence+=1;fresh_queries+=1
            row=dict(observation_id=sequence,robot_id=source.robot_id,tool_symbol=source.tool_id,q7=q.tolist(),
                self_clearance_m=own_distance,self_pair=own_pair,body_scenarios=bodies,
                minimum_body_m=min(v['clearance_m']for v in bodies),
                valid=bool(own_distance>=.001 and all(v['clearance_m']>=.001 and v['status']=='separated'for v in bodies)),
                physical_scene=source.context.scene_hash,fresh_geometry_query=True,peer_queries=0,joint_verified=False,
                clearance_values_are_lower_bounds=True,translation_distance_bound_enabled=args.translation_distance_bound)
            observed[key]=row;stream.write(json.dumps(row,separators=(',',':'))+'\n');stream.flush()
            return row
        def check_corridor_edge(source,arm,a,b,phase,budget_available,*,from_known_initial_component,anchor_source=None,saved_state=None):
            radii=_tcp_axis_radii(arm)
            if radii is None:return dict(status='geometry_guided_failure',reason='air_speed_bound_unavailable',
                failure=dict(reason='air_speed_bound_unavailable'),sampling_state=None,qualified_paths=[],duration_s=None,observations=[])
            a=np.asarray(a,float);b=np.asarray(b,float);delta=np.abs(b-a)
            duration,count=corridor_timing(delta,radii,planner)
            binding=dict(source_q7=a.tolist(),target_q7=b.tolist(),duration_s=duration,subdivisions=count,
                robot_id=source.robot_id,tool_symbol=source.tool_id,physical_scene=source.context.scene_hash,
                profile_id=packet['profile_id'])
            checked_before=[]
            if saved_state is not None:
                if any(saved_state.get(k)!=v for k,v in binding.items()):
                    raise ValueError('Saved entry dense edge differs from the current exact motion')
                checked_before=saved_state['checked_sample_indices']
                if len(set(checked_before))!=len(checked_before)or any(i<0 or i>count for i in checked_before):
                    raise ValueError('Invalid saved dense sampling indices')
            order=list(dict.fromkeys([0,count,*range(1,count)]));ordered={};failure=None
            # Re-observe saved exact samples to obtain current-file references.
            # A missed physical-state cache is a real query on the same budget.
            for index in [*checked_before,*[i for i in order if i not in checked_before]]:
                if not budget_available():
                    failure=dict(reason='air_connection_budget_pending',sample_index=index,
                        checked=len(ordered),required=count+1);break
                q=a if index==0 else b if index==count else a+(b-a)*(index/count)
                row=observe(source,q);ordered[index]=row
                if not row['valid']:
                    failure=dict(reason=row.get('reason','body_or_self_clearance'),sample_index=index,
                        observation_id=row.get('observation_id'),observation=row,
                        observation_file=str(out/'body_self_observations.jsonl'));break
            state=dict(binding,checked_sample_indices=list(ordered),
                next_order_index=next((i for i,k in enumerate(order)if k not in ordered),len(order)),
                observation_ids_are_current_output_only=True,complete=failure is None)
            end_index=0
            while end_index+1 in ordered and ordered[end_index+1]['valid']:end_index+=1
            paths=[]
            if ordered.get(0,{}).get('valid')and end_index>0:
                end=b if end_index==count else a+(b-a)*(end_index/count)
                ids=[ordered[i]['observation_id']for i in range(end_index+1)]
                identity=dict(binding,phase=phase,verified_last_sample=end_index)
                path=dict(air_path_id='entry_air:'+sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                    robot_id=source.robot_id,phase=phase,q7=[a.tolist(),end.tolist()],
                    time_s=[0.,duration*end_index/count],tool_symbol=source.tool_id,
                    tool_symbols=[source.tool_id,source.tool_id],glue_on=[False,False],
                    anchor_source=anchor_source,profile_id=packet['profile_id'],body_self_verified=True,
                    complete_connection=failure is None,from_known_initial_component=from_known_initial_component,
                    initial_prefix_current_sampling_verified=False,
                    target_not_reached=end_index<count,accepted=False,joint_verified=False,
                    static_component=dict(observation_ids=ids,body_shifts_m=[0.,-.001,.001],
                        thresholds_m=dict(body=.001,self=.001),current_required_sampling_complete=True,
                        clearance_values_are_lower_bounds=True,sampling=dict(maximum_time_step_s=.025,
                            maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
                            all_generated_command_nodes=True,checked_state_count=len(ids))),
                    time_parameterisation='serial_axis_displacement_radius_bound_with_5percent_margin',
                    air_tcp_speed_limit_m_s=planner.air_speed,retained_initial_component_sampling_scope='inherit_only_matching_existing_records')
                paths.append(path)
            return dict(status='passed'if failure is None else'search_pending'if failure['reason']=='air_connection_budget_pending'
                else'geometry_guided_failure',reason=None if failure is None else failure['reason'],
                failure=failure,sampling_state=state,qualified_paths=paths,duration_s=duration,
                observations=[r.get('observation_id')for r in ordered.values()])
        def connect_corridor(source,arm,mode_id,state,phase,budget_available,*,source_u):
            anchors=[a for a in packet.get('corridor_anchors',{}).get(source.robot_id,[])
                if np.array_equal(planner.generator.arm(source.robot_id,a['tool_symbol']).mount,arm.mount)]
            if not anchors:return None,dict(reason='no_initial_component_anchor')
            weights=np.array([3.,1.,1.,1.,.5,.5,.5])
            anchors=sorted(anchors,key=lambda a:float(np.linalg.norm((np.asarray(a['q7'])-state)*weights)))
            # Learned style ranks actual off-glue anchors; hard queries still decide each edge.
            phase_name='approach'if phase in ('approach','interior_connection')else'retreat'
            style_prediction=relative_styles.get(source.tool_id,{}).get(phase_name)
            if style_prediction is not None:
                from entry_style_context import describe_anchor
                actual_point=arm.process_point(state)[0]
                actual_u=float(source_u)
                scored=[]
                for anchor in anchors:
                    anchor_point=arm.process_point(anchor['q7'])[0]
                    detail=(None if np.linalg.norm(anchor_point-actual_point)<=.001 else
                        describe_anchor(style_curve,anchor_point,actual_u,phase_name,style_prediction))
                    scored.append((anchor,detail))
                # Near-zero connections and equal style scores retain the old q-distance order.
                scored.sort(key=lambda item:(0 if item[1]is None else 1,
                    0. if item[1]is None else -item[1]['style_score']))
                anchors=[anchor for anchor,_ in scored]
                record.setdefault('learned_corridor_style_ordering',[]).append(dict(phase=phase_name,
                    tool_symbol=source.tool_id,source_u=actual_u,
                    ordered_anchor_scores=[dict(anchor_id=a.get('anchor_id'),detail=d)for a,d in scored],
                    original_served_anchor_limit=4,geometry_admission_changed=False))
            selected=[]
            for anchor in anchors:
                if all(np.linalg.norm((np.asarray(anchor['q7'])-np.asarray(old['q7']))*weights)>.12 for old in selected):
                    selected.append(anchor)
                if len(selected)==4:break
            failures=[];prefixes=[]
            for anchor_index,anchor in enumerate(selected):
                other=np.asarray(anchor['q7']);enters=phase in ('approach','interior_connection')
                a,b=(other,state)if enters else(state,other)
                checked=check_corridor_edge(source,arm,a,b,phase,budget_available,
                    from_known_initial_component=enters,anchor_source=anchor)
                if checked['status']!='passed':
                    for prefix in checked['qualified_paths']:
                        prefix.update(air_path_id=mode_id+':'+phase+':prefix:'+str(anchor_index),
                            phase='air_search_prefix',source_connection_phase=phase,from_known_initial_component=enters)
                        prefixes.append(prefix)
                    failures.append(dict(anchor=anchor,failure=checked['failure']));continue
                path=checked['qualified_paths'][0]
                selection=[]
                if anchor['tool_symbol']!=source.tool_id:
                    selection=[dict(time_s=0. if enters else checked['duration_s'],q7=other.tolist(),glue_on=False,
                        from_tool=anchor['tool_symbol']if enters else source.tool_id,
                        to_tool=source.tool_id if enters else anchor['tool_symbol'])]
                path.update(air_path_id=mode_id+':'+phase,nozzle_selection_events=selection,from_known_initial_component=enters)
                return path,None
            exhausted=any(item['failure']['reason']=='air_connection_budget_pending'for item in failures)
            return None,dict(reason='air_connection_budget_pending'if exhausted else'direct_corridor_candidates_interfered',
                anchors=failures,retained_air_prefixes=prefixes)
        for task_index,task in enumerate(args.task_ids):
            request=requests[task];old=request.get('original_mode');began=started if task_index==0 else perf_counter();query_start=fresh_queries;reuse_start=reused_queries
            strategy_order=None
            if mode_strategy is not None:
                ranked=mode_strategy(planner.curves[task].source_points_m)
                order=ranked['ordered_tools']
                if not order or len(order)!=len(set(order)):
                    raise ValueError('Mode strategy must return distinct physical tool candidates')
                strategy_order={tool:index for index,tool in enumerate(order)}
                event('learned_mode_strategy',task_id=task,**ranked,physical_acceptance_claimed=False)
            relative_styles=ranked.get('relative_strategy_by_tool',{})if mode_strategy is not None else{}
            style_curve=None
            if relative_styles:
                from entry_style_context import curve_geometry
                style_curve=curve_geometry(planner.curves[task].source_points_m,planner.curves[task].source_progress)
            if task_index:task_deadline=began+args.task_wall_s
            record=dict(task_id=task,category=request['category'],attempts=[],status='searching',body_self_verified=False,
                failed_progress_memory=list(prior_failed_progress.get(task,[])),mode_ids=[],
                prior_service_counts=prior_services.get(task,dict(entries={},choices={})),
                entry_search_domain=ledger_sources.get(task,{}).get('entry_search_domain','local_seed_neighborhood'))
            if (entry_packet and args.entry_point_only and old is None
                    and task not in ledger_sources and task not in preferred
                    and not record['prior_service_counts']['choices']):
                order=cold_search_order(entry_tasks[task]['entry_candidates'],packet['profile']['robots'],
                                        planner.spacing,args.maximum_queries_per_task)
                if order:
                    record.update(entry_search_domain='registered_axes',target_first=order)
            if mode_strategy is not None:record['learned_mode_strategy']=ranked
            records.append(record);save();event('task_started',task_id=task,category=request['category'])
            if old is not None:
                oldtool=old['tool_symbol'];oldarm=planner.generator.arm(old['robot_id'],oldtool)
                prior_q=np.asarray(old['process']['q7']);old_progress=np.asarray(old['process']['source_u'])
                old_rotations=np.asarray([oldarm.tool(q)[:3,:3]for q in prior_q])
                prior_kind='historical_native_tool_pose_at_task_start'
            else:
                prior=request['entry_pose_prior'];oldtool=prior['tool_symbol']
                oldarm=planner.generator.arm(prior['robot_id'],oldtool)
                prior_q=np.repeat(np.asarray(prior['q7'])[None,:],2,axis=0)
                old_progress=np.asarray([0.,1.])
                old_rotations=np.repeat(oldarm.tool(prior_q[0])[None,:3,:3],2,axis=0)
                prior_kind='current_reachable_entry_tool_pose_soft_prior'
            oldR=old_rotations[0]
            reference_samples=_reference_samples(planner.curves[task],planner.spacing,
                [float(e['nearest_source_u'])for e in entry_tasks[task]['entry_candidates']
                    if 0.<=float(e['nearest_source_u'])<=1.]) if entry_packet else None
            axis=oldR@oldarm.spray_axis;won=False;seen_process_states=set()
            qualified=qualified_current_proposal_keys(requests[task]['current_process_modes'],task,packet['profile_id'])
            seen_process_states.update(qualified)
            record['target_budgets']=[]
            entry_hard_candidate=None;entry_hard_served=False;entry_hard_open=False
            if args.entry_point_only and entry_packet:
                eligible=[row for row in entry_hard_histories.values()if row['work']['task_id']==task and row['work']['policy']==V1_POLICY
                    and row['work']['reference_revision']==planner.curves[task].reference_revision
                    and row['work']['profile_id']==packet['profile_id']
                    and((not row['work']['complete']and entry_identity_key(entry_next_identity(row['work']))not in closed_entry_hard_steps)
                        or(complete_hard_entry(row['attempt'])
                            and not(row['attempt'].get('failure')or{}).get('ordinary_finite_episode_already_closed')
                            and(row['attempt']['robot_id'],row['attempt']['tool_symbol'],
                                tuple(tuple(q)for q in point_partial(row['attempt']).get('q7',[])))not in qualified))]
                eligible.sort(key=lambda row:(bool(row['work']['complete']),bool(row['work'].get('pending_edge'))or
                    (row['work'].get('hard_predecessor_step')or{}).get('phase')in('feedback','solve','whole_state_check'),
                    row['work']['fraction'][-1],row['history_order']),reverse=True)
                for row in eligible:
                    entry_attempt=row['attempt'];work=row['work'];rid=entry_attempt['robot_id'];tool=entry_attempt['tool_symbol']
                    target=next((t for t in request['targets']if t['robot_id']==rid),None)
                    if (target is None or work['source_initial_q7']!=packet['profile']['robots'][rid]['initial_q7']
                            or work['source_initial_tool_symbol']!=packet['profile']['robots'][rid]['source_initial_tool_symbol']):continue
                    source=source_for(rid,tool,target['e1_bounds_m'])
                    if source.context.scene_hash!=work['physical_scene']:continue
                    anchor=reconnect_entry_anchor(work,entry_attempt,row['source'])
                    if anchor is None:continue
                    entry_hard_candidate=dict(row,anchor=anchor)
                    if complete_hard_entry(entry_attempt):
                        point_row=row
                        if point_workflow_key(entry_attempt)is None:
                            # An entry-rebind pause points directly to the last actual along row, never relabels its IDs.
                            point_source=entry_attempt['entry_continuation_source']
                            if (point_source['output'],point_source['process_modes_sha256'],point_source['attempt_index'])==(
                                    row['output'],row['process_modes_sha256'],row['history_order'][2]):
                                raise ValueError('Completed entry continuation cannot point to itself')
                            origin=contact_history_sources[(point_source['output'],point_source['process_modes_sha256'])]['data']
                            original=next(item for item in origin['records']if item['task_id']==task)['attempts'][point_source['attempt_index']]
                            if (point_workflow_key(original)is None or not complete_hard_entry(original)
                                    or entry_binding(entry_partial(original))!=entry_binding(work)):
                                raise ValueError('Completed entry continuation source differs from its actual fixed-entry workflow')
                            point_row=dict(row,attempt=original,output=point_source['output'],
                                process_modes_sha256=point_source['process_modes_sha256'],history_order=tuple(point_source['history_order']),source=point_source)
                        current=json.loads(json.dumps(point_row['attempt']));workflow=point_workflow_key(current)
                        entry_hard_candidate['source']=point_row['source']
                        contact_work=recover_contact_work(task,point_row)
                        if contact_work is not None:
                            current['_contact_revision_work']=contact_work
                            if(current.get('failure')or{}).get('point_search_state')is not None:
                                current['failure']['point_search_state']['contact_revision_work']=contact_work
                        current['_closed_ordinary_branch_work']=[dict(item['terminal'],history_source=item['source_reference'])
                            for item in closed_ordinary_work.get(task,{}).values()if item['workflow']==workflow]
                        entry_hard_candidate['attempt']=current
                    break
            targets=request['targets']
            if record.get('target_first') and len(targets)>1:
                targets,scores=order_parked_targets(targets,request['source_points_m'],
                    packet['profile']['robots'],packet['ownership_policy'])
                record['parked_target_order']=dict(scores=scores,
                    before=[t['robot_id'] for t in request['targets']],
                    after=[t['robot_id'] for t in targets])
            if entry_packet and args.entry_point_only and not preferred.get(task) and old is None:
                targets=sorted(targets,key=lambda t:min((s['predicted_error_m'] for s in
                    t.get('relative_seeds',{}).values()),default=float('inf')))
            if entry_packet and interrupted_follow_span(preferred.get(task)):
                # Retain the budget split and all other arms. Try the observed
                # long prefix before projecting a new start on another rail.
                resumed_robot=preferred[task]['robot_id']
                targets=sorted(targets,key=lambda t:t['robot_id']!=resumed_robot)
            if entry_hard_candidate is not None:
                work=entry_hard_candidate['work'];attempt=entry_hard_candidate['attempt']
                entry_hard_open=(work.get('hard_predecessor_method')=='valid_prefix_hard_step/v1'
                    and attempt['status']=='search_pending'
                    and((not work['complete']and entry_identity_key(entry_next_identity(work))not in closed_entry_hard_steps)
                        or(work['complete']and complete_hard_entry(attempt)and point_workflow_key(attempt)is not None
                            and(attempt['robot_id'],attempt['tool_symbol'],tuple(tuple(q)for q in point_partial(attempt).get('q7',[])))not in qualified
                            and not(attempt.get('failure')or{}).get('ordinary_finite_episode_already_closed'))))
                if entry_hard_open:
                    targets=sorted(targets,key=lambda target:target['robot_id']!=attempt['robot_id'])
            # A checked pair of process endpoints deserves one attempt before
            # spending another pass on an obstructed gun-off entry.
            targets=sorted(targets,key=lambda target:not any(
                h.get('reoriented_after_contact') for h in target.get('relative_seeds',{}).values()))
            for target_index,target in enumerate(targets):
                if perf_counter()>=task_deadline:break
                if won:
                    if not args.entry_point_only or not args.connect_known_corridors:break
                    # A surface seed on another rail has its own access corridor.
                    # Only spend the remaining task budget while no connection exists.
                    if any(m.get('initial_component_connection_available') for m in modes if m['task_id']==task):break
                    if not any(h.get('surface_projected') for h in target.get('relative_seeds',{}).values()):continue
                rid=target['robot_id'];bounds=np.asarray(target['e1_bounds_m']);seed=np.asarray(target['seed_q7'])
                # Ordinary untried candidates retain each arm's fair share.
                # An exact retained incomplete-entry candidate may instead use
                # what remains of the original task's finite budget.
                remaining_targets=len(targets)-target_index
                target_started=perf_counter();target_query_start=fresh_queries
                target_wall_s=max(0.,task_deadline-target_started)/remaining_targets
                target_query_allowance=max(0,args.maximum_queries_per_task-(fresh_queries-query_start))//remaining_targets
                target_deadline=target_started+target_wall_s
                target_query_end=target_query_start+target_query_allowance
                active_outlet_budget=None;outlet_started=None;outlet_query_start=None
                qualification_active=False;retained_candidate_task_share_active=False;retained_frontier_target_share_active=False
                def target_budget_available():
                    return perf_counter()<target_deadline and fresh_queries<target_query_end
                def budget_available():
                    if qualification_active or retained_candidate_task_share_active:
                        # Complete-proposal qualification and this retained candidate
                        # share only the original task's remaining wall/query allowance.
                        return perf_counter()<task_deadline and fresh_queries-query_start<args.maximum_queries_per_task
                    if retained_frontier_target_share_active:return target_budget_available()
                    if active_outlet_budget is not None and active_outlet_budget.get('transfer_progress') and target_budget_available():
                        used=active_outlet_budget['actual_fresh_queries']+fresh_queries-outlet_query_start
                        elapsed=active_outlet_budget['actual_wall_s']+perf_counter()-outlet_started
                        if used>=active_outlet_budget['allocated_fresh_queries'] or elapsed>=active_outlet_budget['allocated_wall_s']:
                            done,total=active_outlet_budget['transfer_progress']
                            reserve_nearby_follow(outlet_budgets,tool,done,total,used,elapsed,transfer=transfer)
                    return target_budget_available() and (active_outlet_budget is None or
                        (active_outlet_budget['actual_wall_s']+perf_counter()-outlet_started<active_outlet_budget['allocated_wall_s']
                        and active_outlet_budget['actual_fresh_queries']+fresh_queries-outlet_query_start<active_outlet_budget['allocated_fresh_queries']))
                def finish_outlet_attempt():
                    nonlocal active_outlet_budget
                    if active_outlet_budget is not None:
                        active_outlet_budget['actual_wall_s']+=perf_counter()-outlet_started
                        active_outlet_budget['actual_fresh_queries']+=fresh_queries-outlet_query_start
                        active_outlet_budget.pop('transfer_progress',None)
                        active_outlet_budget=None
                target_budget=dict(robot_id=rid,allocated_wall_s=target_wall_s,
                    allocated_fresh_queries=target_query_allowance,remaining_targets=remaining_targets)
                record['target_budgets'].append(target_budget)
                event('target_budget_started',task_id=task,**target_budget)
                oldrails=prior_q[:,0]
                # Keep controls inside the unchanged hard limits so Bernstein
                # evaluation cannot round a boundary node a few ulps outside.
                control_bounds=bounds+np.array([1e-8,-1e-8])
                base_rails=np.clip(np.interp(np.linspace(0,1,4),np.linspace(0,1,len(oldrails)),oldrails),*control_bounds)
                orientations=[(0.,[0.,0.,0.]),(.5235987756,[0.,0.,0.]),(-.5235987756,[0.,0.,0.]),
                    (0.,[.5235987756,0.,0.]),(0.,[-.5235987756,0.,0.]),
                    (0.,[0.,.5235987756,0.]),(0.,[0.,-.5235987756,0.])]
                if args.wide_orientations:
                    orientations.extend((0.,[angle if k==axis_index else 0. for k in range(3)])
                        for angle in (np.pi/12,-np.pi/12,np.pi/3,-np.pi/3,np.pi/2,-np.pi/2,2*np.pi/3,-2*np.pi/3,np.pi)
                        for axis_index in range(3))
                    orientations.extend((angle,[0.,0.,0.])for angle in (np.pi/2,-np.pi/2,np.pi))
                tools=[oldtool,*[t for t in ('ECCO_0_50_NEW','ECCO_45_50_NEW','ECCO_75_50_NEW')if t!=oldtool]]
                robot=packet['profile']['robots'][rid]
                rail_direction=np.asarray(robot['e1_world_displacement_per_m'],float)
                centered=float(np.dot(np.asarray(request['source_centroid_m'])-
                    np.asarray(robot['world_from_base_zero_m'])[:3,3],rail_direction)/np.dot(rail_direction,rail_direction))
                rail_options=[base_rails,np.full(4,np.clip(centered,*control_bounds)),
                    np.clip(base_rails+.1,*control_bounds),np.clip(base_rails-.1,*control_bounds),
                    *[np.full(4,bounds[0]+fraction*(bounds[1]-bounds[0]))for fraction in (.25,.5,.75)]]
                if args.wide_orientations:
                    rail_options=[np.full(4,np.clip(centered+offset,*control_bounds))
                        for offset in (0.,-.25,.25,-.5,.5)]+rail_options
                choices=[(rails,roll,tilt,tool)for rails in rail_options for roll,tilt in orientations for tool in tools]
                unique={}
                for rails,roll,tilt,tool in choices:
                    key=(*np.round(rails,12),round(roll,12),*np.round(tilt,12),tool)
                    unique.setdefault(key,(rails,roll,tilt,tool))
                alternate=np.asarray(target['initial_q7'])
                seed_order=(alternate,seed)if args.wide_orientations else(seed,alternate)
                if args.connect_known_corridors:
                    anchors=packet.get('corridor_anchors',{}).get(rid,[])
                    near=sorted(anchors,key=lambda a:float(np.linalg.norm((np.asarray(a['q7'])-seed)*np.array([3.,1.,1.,1.,.5,.5,.5]))))[:2]
                    seed_order=tuple(np.asarray(a['q7'])for a in near)+seed_order
                if args.connect_known_corridors:
                    groups={}
                    for entry in unique.values():
                        rails,roll,tilt,_=entry
                        groups.setdefault((*map(float,rails),float(roll),*map(float,tilt)),[]).append(entry)
                    # Try each physical outlet before spending the whole feedback
                    # budget on wrist equivalents of one disconnected outlet.
                    choices=[(*entry,candidate_seed,branch_rank)for group in groups.values()
                        for branch_rank in range(args.continuous_branch_count)
                        for candidate_seed in seed_order for entry in group]
                else:
                    choices=[(*entry,candidate_seed,branch_rank)for entry in unique.values()
                        for candidate_seed in seed_order for branch_rank in range(args.continuous_branch_count)]
                anchor_choices={};learned_choices={};near_entries={};near_choice=None;relative_choices={}
                if entry_packet:
                    choices=[]
                    entry_options=[];seen_entries=set();entry_virtual_points={}
                    curve=planner.curves[task]
                    source_points=np.asarray(curve.source_points_m);source_progress=np.asarray(curve.source_progress)
                    active=preferred.get(task)
                    for preferred_entry in entry_tasks[task]['entry_candidates']:
                        anchor=entry_anchors[preferred_entry['anchor_id']]
                        if anchor['robot_id']!=rid:continue
                        anchor_arm=planner.generator.arm(rid,anchor['tool_symbol'])
                        for entry_tool in [anchor['tool_symbol'],*[t for t in tools if t!=anchor['tool_symbol']]]:
                            entry_arm=planner.generator.arm(rid,entry_tool)
                            if not np.array_equal(entry_arm.mount,anchor_arm.mount):continue
                            key=(entry_tool,tuple(anchor['q7']))
                            if key in seen_entries:continue
                            seen_entries.add(key)
                            # The retained physical state is only an IK seed for
                            # another outlet. Reproject that outlet's own 50 mm
                            # point; its old outlet's progress is not transferable.
                            point=entry_arm.process_point(anchor['q7'])[0]
                            entry_virtual_points[entry_tool,tuple(anchor['q7'])]=point
                            if len(source_points)>1:
                                edges=np.diff(source_points,axis=0);squared=np.sum(edges*edges,axis=1)
                                fractions=np.clip(np.sum((point-source_points[:-1])*edges,axis=1)/np.maximum(squared,1e-30),0.,1.)
                                distances=np.linalg.norm(point-(source_points[:-1]+fractions[:,None]*edges),axis=1)
                                segment=int(np.argmin(distances));distance=float(distances[segment])
                                endpoint=float(source_progress[segment]+fractions[segment]*np.diff(source_progress)[segment])
                            else:endpoint=0.;distance=float(np.linalg.norm(point-source_points[0]))
                            if (distance<=planner.spacing and anchor.get('complete_initial_component_path_available')
                                    and not np.array_equal(anchor['q7'],robot['initial_q7'])):
                                near_entries[key]=(distance,endpoint)
                            if record['entry_search_domain']=='registered_axes' and key not in near_entries:
                                retained=(active is not None and active['robot_id']==rid and active['tool_symbol']==entry_tool
                                    and active['seed_q7']==list(map(float,anchor['q7'])))
                                if retained:endpoint=float(active['entry_source_u'])
                                else:
                                    scene=source_for(rid,entry_tool,bounds).context.scene_hash
                                    failed=failed_entry_progress.get(task,{}).get((rid,entry_tool,scene),())
                                    if failed:
                                        sample_u=reference_samples['u'];arc=reference_samples['arc_progress']
                                        failed_arc=np.interp(sorted(failed),sample_u,arc)
                                        gaps=np.min(np.abs(arc[:,None]-failed_arc[None,:]),axis=1)
                                        proximity=np.linalg.norm(reference_samples['points_m']-point,axis=1)
                                        index=min(range(len(sample_u)),key=lambda i:(-float(gaps[i]),float(proximity[i]),float(sample_u[i])))
                                        endpoint=float(sample_u[index])
                                    elif (distance>planner.spacing and
                                          np.array_equal(anchor['q7'],robot['initial_q7'])):
                                        endpoint=reach_limited_start(entry_arm,source_points,source_progress,
                                                                     endpoint,planner.spacing)
                            # One progress per pair; keep the original anchor ordering and variant count.
                            entry_options.append((anchor,entry_tool,endpoint,distance))
                    active_entry=entry_partial(active)if active is not None else{}
                    def entry_priority(option):
                        anchor,tool,endpoint,distance=option
                        continuing=(active_entry and active['robot_id']==rid and active['tool_symbol']==tool
                            and anchor['q7']==active_entry['anchor_q7']and endpoint==active_entry['entry_source_u'])
                        return (0 if continuing else 1,distance)
                    # The distance belongs to the selected physical outlet, not
                    # the anchor's old outlet. Full exact-choice priority follows.
                    entry_options.sort(key=entry_priority)
                    hint=request.get('independent_point_seed');hint_entry_anchor_id=None
                    if record['entry_search_domain']=='registered_axes'and hint is not None and hint['robot_id']==rid:
                        # Reuse one existing option; leave the unfinished exact anchored work unchanged.
                        for option_index,(anchor,entry_tool,endpoint,distance)in enumerate(entry_options):
                            if entry_tool!=hint['tool_symbol']:continue
                            if (active is not None and active['robot_id']==rid and active['tool_symbol']==entry_tool
                                    and active['seed_q7']==anchor['q7']):continue
                            entry_options[option_index]=(anchor,entry_tool,hint['entry_source_u'],distance)
                            hint_entry_anchor_id=anchor['anchor_id'];break
                    # Score final u, after the independent-point hint has selected its existing slot.
                    entry_options=entry_lengths(entry_options,planner.curves[task],entry_virtual_points)
                    entry_options.sort(key=entry_priority)
                    if relative_styles:
                        from entry_style_context import describe_anchor
                        entry_style_scores={}
                        def style_priority(option):
                            anchor,tool,endpoint,distance=option
                            continuing=entry_priority(option)[0]==0
                            prediction=relative_styles.get(tool,{}).get('approach')
                            detail=(None if prediction is None else describe_anchor(style_curve,
                                entry_virtual_points[tool,tuple(anchor['q7'])],endpoint,'approach',prediction))
                            entry_style_scores[anchor['anchor_id'],tool,endpoint]=detail
                            tool_logit=float(ranked['scores'][tool])
                            joint_energy=tool_logit+(0. if detail is None else detail['style_score'])
                            return entry_order(continuing,distance,planner.spacing,joint_energy)
                        entry_options.sort(key=style_priority)
                        record.setdefault('learned_entry_style_ordering',[]).append(dict(robot_id=rid,
                            original_candidate_count=len(entry_options),all_candidates_retained=True,
                            decoding_policy='entry_steps_then_tool_energy/v1',spacing_m=planner.spacing,
                            joint_energy_formula='raw_tool_logit + fixed_style_score',
                            original_group_round_robin_preserved=True,
                            continuing_and_near_zero_priority_preserved=True,
                            ordered_anchor_scores=[dict(anchor_id=a['anchor_id'],tool_symbol=t,source_u=u,
                                distance_m=dist,nominal_steps=max(1,ceil(dist/planner.spacing)),
                                tool_logit=float(ranked['scores'][t]),
                                joint_energy=float(ranked['scores'][t])+(0. if entry_style_scores[a['anchor_id'],t,u]is None
                                    else entry_style_scores[a['anchor_id'],t,u]['style_score']),
                                detail=entry_style_scores[a['anchor_id'],t,u])for a,t,u,dist in entry_options],
                            geometry_admission_changed=False))
                    for anchor,entry_tool,endpoint,entry_distance in entry_options:
                        aq=np.asarray(anchor['q7']);anchor_rail=float(aq[0])
                        shifted=base_rails+(anchor_rail-float(np.interp(endpoint,np.linspace(0.,1.,4),base_rails)))
                        arc=float(np.interp(endpoint,reference_samples['u'],reference_samples['arc_progress']))
                        weights=np.asarray([(1.-arc)**3,3.*arc*(1.-arc)**2,3.*arc*arc*(1.-arc),arc**3])
                        anchored_reference=base_rails.copy();free=weights>1e-14
                        target_rail=float(np.clip(anchor_rail,*control_bounds))
                        # Project the old rail profile onto this reachable entry
                        # while keeping the unchanged 3.2 m interval. At an
                        # endpoint this changes only its one endpoint control.
                        for _ in range(5):
                            residual=target_rail-float(weights@anchored_reference)
                            if abs(residual)<1e-12 or not np.any(free):break
                            proposed=anchored_reference[free]+residual*weights[free]/float(weights[free]@weights[free])
                            indices=np.flatnonzero(free)
                            anchored_reference[free]=np.clip(proposed,*control_bounds)
                            free[indices[(proposed<=control_bounds[0])|(proposed>=control_bounds[1])]]=False
                        anchored_rails=[np.full(4,anchor_rail),anchored_reference,np.clip(shifted,*control_bounds)]
                        if args.wide_orientations:
                            weight=(np.linspace(1.,0.,4)if endpoint==1. else np.linspace(0.,1.,4)
                                if endpoint==0. else np.linspace(0.,1.,4)-endpoint)
                            anchored_rails.extend(np.clip(anchor_rail+weight*dr,*control_bounds)
                                for dr in (-.05,.05,-.15,.15,-.3,.3))
                        entry_tilts=[[0.,0.,0.]]
                        if args.wide_orientations:
                            angular_pairs=([(sign*magnitude,axis_index)for magnitude in (np.pi/12,np.pi/6)
                                for axis_index in range(3)for sign in (1.,-1.)]
                                if getattr(args,'entry_angular_first',False)else
                                [(angle,axis_index)for angle in (np.pi/12,-np.pi/12,np.pi/6,-np.pi/6)
                                    for axis_index in range(3)])
                            entry_tilts.extend([angle if j==axis_index else 0. for j in range(3)]
                                for angle,axis_index in angular_pairs)
                        near_entry=entry_distance<=.001
                        if not near_entry:
                            if getattr(args,'entry_angular_first',False):
                                entry_offsets=[(0.,[0.,0.,0.])]
                                entry_offsets.extend((0.,tilt)for tilt in entry_tilts[1:])
                                entry_offsets.extend((dr,[0.,0.,0.])for dr in (-.05,.05,-.15,.15,-.3,.3))
                                entry_offsets.extend((dr,tilt)for tilt in entry_tilts[1:]for dr in (-.1,.1))
                            else:
                                entry_offsets=[(dr,[0.,0.,0.])for dr in (0.,-.05,.05,-.15,.15,-.3,.3)]
                                entry_offsets.extend((dr,tilt)for tilt in entry_tilts[1:]for dr in (0.,-.1,.1))
                            if record['entry_search_domain']=='registered_axes':
                                # The registered first point may use the whole
                                # legal rail domain. An air anchor supplies the
                                # arm seed, not a hidden rail-neighborhood bound.
                                projected=float(np.clip(centered,*control_bounds))
                                entry_offsets.insert(0,(projected-anchor_rail,[0.,0.,0.]))
                            for dr,entry_rotation_offset in entry_offsets:
                                selected_rails=np.full(4,np.clip(anchor_rail+dr,*control_bounds))
                                for rank in range(args.continuous_branch_count):
                                    choice=(selected_rails,0.,[0.,0.,0.],entry_tool,aq,rank)
                                    anchor_choices[id(choice)]=(anchor,endpoint,'entry_relative_historical_field',entry_rotation_offset)
                                    choices.append(choice)
                        direction_fields=['entry_relative_historical_field','entry_constant_tool_pose']
                        if args.entry_relax_to_reference:
                            direction_fields=[f'entry_blended_historical_field_{fraction}'for fraction in (.25,.5,1.)]+direction_fields
                        for direction_field in direction_fields:
                            options=[(rails,[0.,0.,0.])for rails in anchored_rails]
                            options.extend((rails,tilt)for tilt in entry_tilts[1:]for rails in anchored_rails[:1])
                            options.extend((rails,tilt)for tilt in entry_tilts[1:]for rails in anchored_rails[2:])
                            for selected_rails,entry_tilt in options:
                                for rank in range(args.continuous_branch_count):
                                    choice=(*[selected_rails,0.,entry_tilt,entry_tool],aq,rank)
                                    anchor_choices[id(choice)]=(anchor,endpoint,direction_field,[0.,0.,0.])
                                    choices.append(choice)
                    if args.entry_point_only:
                        for port,relative in target.get('relative_seeds',{}).items():
                            if near_entries and not relative.get('reoriented_after_contact'):continue
                            option=next((e for e in entry_options if e[1]==port),None)
                            if option is None or relative['predicted_error_m']>=option[3]:continue
                            a=option[0];q_hint=np.asarray(relative['q7'])
                            rot=planner.generator.arm(rid,port).tool(q_hint)[:3,:3]
                            rad=Rotation.from_matrix(rot@np.asarray(a['tool_rotation_world']).T).as_rotvec().tolist()
                            candidate=(np.full(4,q_hint[0]),0.,[0.,0.,0.],port,np.asarray(a['q7']),0)
                            anchor_choices[id(candidate)]=(a,relative['entry_source_u'],'entry_constant_tool_pose',rad)
                            relative_choices[id(candidate)]=relative
                            choices.append(candidate)
                    if (mode_strategy is not None and hasattr(mode_strategy,'propose_entry_paths')
                            and mode_strategy.shape_bank is not None):
                        from relative_motion_recovery import entry_recovery_models
                        feedback={}
                        for history in entry_feedback_histories:
                            work=history['work']
                            if (work['task_id']!=task or work['robot_id']!=rid or work['complete']
                                    or work['reference_revision']!=curve.reference_revision):continue
                            anchor=next((a for a in entry_anchors.values()if a['robot_id']==rid and a['q7']==work['anchor_q7']),None)
                            if anchor is None:anchor=reconnect_entry_anchor(work,history['attempt'],history['source'])
                            if anchor is None:continue
                            # Reuse an actually registered safe prefix as the next
                            # recovery root. A failed intermediate TCP target is an
                            # air-routing choice, not a mandatory process point.
                            reused_prefix_nodes=0
                            for prefix_index in range(len(work['q7'])-1,0,-1):
                                terminal=next((a for a in entry_anchors.values()
                                    if a['robot_id']==rid and a['tool_symbol']==work['tool_symbol']
                                    and a['q7']==work['q7'][prefix_index]
                                    and a['current_static_sampling_complete']is True),None)
                                if terminal is not None:
                                    anchor=terminal;reused_prefix_nodes=prefix_index;break
                            models=entry_recovery_models(history['attempt'])
                            if not models:continue
                            key=(work['tool_symbol'],tuple(anchor['q7']),work['entry_source_u'])
                            priority=(work['fraction'][-1],history['history_order'])
                            if key not in feedback or priority>feedback[key][0]:feedback[key]=(priority,history,anchor,models,reused_prefix_nodes)
                        for _,history,anchor,models,reused_prefix_nodes in feedback.values():
                            work=history['work'];tool=work['tool_symbol']
                            origin=planner.generator.arm(rid,tool).process_point(anchor['q7'])[0]
                            samples=_reference_samples(curve,planner.spacing,(float(work['entry_source_u']),))
                            sample_index=int(np.argmin(np.abs(samples['u']-work['entry_source_u'])))
                            endpoint=float(samples['u'][sample_index]);goal=samples['points_m'][sample_index]
                            proposals=mode_strategy.propose_entry_paths(origin.tolist(),goal.tolist(),contact_models=models,
                                physical_scene=work['physical_scene'],robot_id=rid,tool_symbol=tool,
                                kinematic_model=trajectory_model_factory(source_for(rid,tool,bounds)))
                            record.setdefault('learned_entry_path_proposals',[]).append(dict(robot_id=rid,tool_symbol=tool,
                                source_entry=history['source'],proposal=proposals,physical_acceptance_claimed=False,
                                verified_prefix_nodes_reused_as_current_anchor=reused_prefix_nodes,
                                actual_recovery_anchor_id=anchor['anchor_id'],
                                source_entry_policy=work['policy'],source_entry_status=history['attempt']['status']))
                            for proposal in proposals.get('candidates',[]):
                                path=proposal['air_entry_path'];key=(task,rid,tool,tuple(anchor['q7']),endpoint,path['sha256'])
                                prior=learned_entry_histories.get(key)
                                if prior is not None and prior['attempt']['status']=='geometry_guided_failure'and not prior['work']['complete']:continue
                                aq=np.asarray(anchor['q7']);field='entry_shape:'+path['sha256']
                                choice=(np.full(4,aq[0]),0.,[0.,0.,0.],tool,aq,0)
                                anchor_choices[id(choice)]=(anchor,endpoint,field,[0.,0.,0.]);choices.append(choice)
                                learned_choices[id(choice)]=dict(path=path,proposal=proposal,source=history['source'],resume=prior,
                                    verified_prefix_nodes_reused=reused_prefix_nodes)
                        # A changed contact direction may decode a new path. Keep an
                        # unfinished older path under its own exact binding as well.
                        existing={(c[3],tuple(map(float,c[4])),anchor_choices[id(c)][1],learned_choices[id(c)]['path']['sha256'])
                            for c in choices if id(c)in learned_choices}
                        for history in learned_entry_histories.values():
                            work=history['work'];attempt=history['attempt']
                            if(work['task_id']!=task or work['robot_id']!=rid or work['complete']
                                    or attempt['status']!='search_pending'or superseded_learned_entry(history)
                                    or work['reference_revision']!=curve.reference_revision):continue
                            key=(work['tool_symbol'],tuple(work['anchor_q7']),work['entry_source_u'],work['air_entry_path']['sha256'])
                            if key in existing:continue
                            anchor=next((a for a in entry_anchors.values()if a['robot_id']==rid and a['q7']==work['anchor_q7']),None)
                            if anchor is None:anchor=reconnect_entry_anchor(work,attempt,history['source'])
                            if anchor is None:continue
                            choice=(np.asarray(attempt['rail_controls_m']),attempt['axial_roll_rad'],list(attempt['world_tilt_rotvec_rad']),
                                attempt['tool_symbol'],np.asarray(attempt['seed_q7']),attempt['continuous_branch_rank'])
                            anchor_choices[id(choice)]=(anchor,attempt['entry_source_u'],attempt['entry_direction_field'],attempt['entry_world_rotation_offset_rad'])
                            choices.append(choice);existing.add(key)
                            learned_choices[id(choice)]=dict(path=work['air_entry_path'],proposal=attempt['learned_entry_proposal'],
                                source=history['source'],resume=history,verified_prefix_nodes_reused=0)
                    # Alternate physically different reachable entries and
                    # outlets before revisiting many wrist variants of one.
                    groups={}
                    for choice in choices:
                        anchor,_,direction_field,_=anchor_choices[id(choice)]
                        groups.setdefault((anchor['anchor_id'],choice[3],direction_field),[]).append(choice)
                    rounds=max(map(len,groups.values()),default=0)
                    priority_ids=set(entry_tasks[task].get('priority_entry_anchor_ids',[]))
                    if getattr(args,'entry_angular_first',False) and priority_ids and groups:
                        # Group indices do not mean the same thing for a
                        # constant pose and an entry-rotation field. Prioritise
                        # actual rotations, not constant-pose rail duplicates.
                        # A finite task budget must see both rotation signs
                        # before an old long failed continuation takes over.
                        priority_groups={}
                        for choice in choices:
                            anchor,_,direction_field,entry_rotation=anchor_choices[id(choice)]
                            if (anchor['anchor_id']in priority_ids and
                                    direction_field=='entry_relative_historical_field'):
                                priority_groups.setdefault((anchor['anchor_id'],choice[3]),[]).append(choice)
                        first_pass=[]
                        for values in priority_groups.values():
                            baseline=next((c for c in values
                                if not np.any(anchor_choices[id(c)][3])and not np.any(c[2])),None)
                            if baseline is not None:first_pass.append(baseline)
                        angular_groups={key:[c for c in values if np.any(anchor_choices[id(c)][3])]
                            for key,values in priority_groups.items()}
                        for index in range(max(map(len,angular_groups.values()),default=0)):
                            first_pass.extend(values[index]for values in angular_groups.values()if index<len(values))
                        prioritised={id(c)for c in first_pass}
                        choices=first_pass+[values[index]for index in range(rounds)
                            for values in groups.values()if index<len(values)and id(values[index])not in prioritised]
                    else:
                        choices=[values[index]for index in range(rounds)
                            for values in groups.values()if index<len(values)]
                # Rank only newly built choices. Actual retained work is restored below
                # and the original service counts retain precedence over this tie order.
                if strategy_order is not None:
                    if any(c[3] not in strategy_order for c in choices):
                        raise ValueError('Mode strategy omitted a generated physical outlet')
                    if not(relative_styles and entry_packet):
                        choices.sort(key=lambda c:strategy_order[c[3]])
                option_point_resumes={}
                if entry_packet:
                    for (owner_robot,owner_tool),owners in pending_point_frontiers.get(task,{}).items():
                        if owner_robot!=rid:continue
                        for owner in owners:
                            frontier_attempt=owner['attempt']
                            restored_entry=retained_entry_choice(frontier_attempt,entry_anchors.values(),control_bounds,
                                lambda:reconnect_entry_anchor(dict(robot_id=rid,anchor_q7=frontier_attempt['seed_q7']),frontier_attempt,owner['source']))
                            if restored_entry is None:
                                event('unfinished_point_option_deferred',task_id=task,robot_id=rid,tool=owner_tool,
                                    source=owner['source'],reason='anchor_or_controls_outside_current_paths')
                                continue
                            restored,entry=restored_entry
                            current=json.loads(json.dumps(frontier_attempt))
                            contact=recover_contact_work(task,owner)
                            if contact is not None:
                                current['_contact_revision_work']=contact
                                current['failure']['point_search_state']['contact_revision_work']=contact
                            same=next((c for c in choices if same_point_follow_choice(frontier_attempt,rid,c,anchor_choices[id(c)])),None)
                            if same is None:
                                choices.append(restored);anchor_choices[id(restored)]=entry;same=restored
                            option_point_resumes[id(same)]=dict(attempt=current,source=owner['source'])
                            event('unfinished_point_option_queued',task_id=task,robot_id=rid,tool=owner_tool,
                                source=owner['source'],whole_state_accepted=False,
                                completed_revisions=(current['failure']['point_search_state'].get('contact_revision_work')or{}).get('completed_revisions_lower_bound'))
                            break
                resume=preferred.get(task);partial_resume_choice=None
                if resume and resume['robot_id']==rid:
                    if entry_packet:
                        # Reorder the existing anchored choice. An inserted bare
                        # tuple has no anchor identity and point-follow skips it.
                        matches=[c for c in choices if same_point_follow_choice(resume,rid,
                            (np.clip(c[0],*control_bounds),*c[1:]),anchor_choices[id(c)])]
                        if (not matches and args.entry_point_only and interrupted_follow_span(resume)
                                and resume.get('entry_search_domain')=='registered_axes'
                                and (resume.get('relative_seed')or{}).get('reoriented_after_contact')
                                and any(c[3]==resume['tool_symbol'] for c in choices)
                                and observed_point_prefix(resume,source_for(rid,resume['tool_symbol'],bounds).context.scene_hash)):
                            restored_entry=retained_entry_choice(resume,entry_anchors.values(),control_bounds,
                                lambda:reconnect_entry_anchor(dict(robot_id=rid,anchor_q7=resume['seed_q7']),resume,preferred_sources[task]))
                            if restored_entry is not None:
                                candidate,entry=restored_entry
                                anchor_choices[id(candidate)]=entry
                                matches=[candidate]
                        if matches:
                            chosen=matches[0];choices=[chosen,*[c for c in choices if c is not chosen]]
                            context=source_for(rid,chosen[3],bounds).context.scene_hash
                            if observed_work_prefix(resume,context):partial_resume_choice=chosen
                            event('resume_entry_prioritized',task_id=task,robot_id=rid,
                                anchor_id=anchor_choices[id(chosen)][0]['anchor_id'],
                                direction_field=anchor_choices[id(chosen)][2],
                                prior_retained_progress=retained_progress(resume))
                    else:
                        choices.insert(0,(np.asarray(resume['rail_controls_m']),resume['axial_roll_rad'],resume['world_tilt_rotvec_rad'],resume['tool_symbol'],
                            np.asarray(resume.get('seed_q7',seed)),resume.get('continuous_branch_rank',0)))
                if entry_packet:
                    services=record['prior_service_counts']
                    positive_resume=bool(partial_resume_choice is not None and
                        (point_partial(resume).get('q7')or(resume.get('entry_search_domain')!='registered_axes'
                            and entry_partial(resume).get('edges'))))
                    partial=point_partial(resume)if resume else{}
                    # Reserve extra qualification time for a whole point sequence,
                    # not a blocked partial prefix that would starve other ports.
                    whole_point_frontier=bool(len(partial.get('q7',[]))>1 and partial.get('geometry_checked_nodes_only')is True
                        and min(partial['source_u'])==0. and max(partial['source_u'])==1.)
                    verified_frontier_target_share=bool(positive_resume and(pending_valid_entry_edge(resume)or whole_point_frontier)
                        and {c[3]for c in choices}<=prior_geometric_outlets.get((task,rid),set()))
                    hint_choice=next((c for c in choices if c is not partial_resume_choice
                        and anchor_choices[id(c)][0]['anchor_id']==hint_entry_anchor_id
                        and c[3]==hint['tool_symbol']),None)if hint is not None and task not in attempted_hint_tasks else None
                    # Prefer a real connected approach within one sampling step
                    # over new long moves from the parked position.
                    if near_entries and args.entry_point_only:
                        local_options=[]
                        for c in choices:
                            if id(c) in learned_choices or id(c) in option_point_resumes:continue
                            anchor,u0,kind,rotation=anchor_choices[id(c)]
                            key=(c[3],tuple(anchor['q7']))
                            if key not in near_entries or u0!=near_entries[key][1]:continue
                            if kind!='entry_relative_historical_field' or any(rotation) or any(c[2]):continue
                            if not np.allclose(c[0],anchor['q7'][0],atol=1e-10,rtol=0.):continue
                            identity=candidate_service_keys(rid,c[3],c[4],np.clip(c[0],*control_bounds),
                                c[1],c[2],kind,rotation,c[5],u0)
                            if services['choices'].get(identity[1],0)==0:
                                local_options.append((near_entries[key][0],c))
                        if local_options:
                            gap,near_choice=min(local_options,key=lambda pair:pair[0])
                            event('adjacent_connected_anchor',task_id=task,robot_id=rid,
                                  tool=near_choice[3],gap_m=gap,anchor_id=anchor_choices[id(near_choice)][0]['anchor_id'])
                    def service_priority(choice):
                        _,entry_u,field,entry_rotation=anchor_choices[id(choice)]
                        keys=candidate_service_keys(rid,choice[3],choice[4],np.clip(choice[0],*control_bounds),
                            choice[1],choice[2],field,entry_rotation,choice[5],entry_u)
                        rank=0 if choice is partial_resume_choice and positive_resume else 1 if choice is hint_choice else 2
                        if id(choice)in option_point_resumes:rank=-2
                        if id(choice) in relative_choices and not services['choices'].get(keys[1]):
                            # Try a new two-ended candidate before secondary stale partials.
                            # The primary verified prefix and interpolation repair stay first.
                            rank=-2.25 if relative_choices[id(choice)].get('both_endpoints_checked') else -1.5
                        if id(choice)in learned_choices:rank=-2 if learned_choices[id(choice)]['resume']is not None else -1
                        if id(choice)in learned_choices and learned_choices[id(choice)].get('verified_prefix_nodes_reused',0)>0:
                            rank=-2.5
                        if choice is partial_resume_choice and positive_resume and point_partial(resume).get('q7'):
                            # Continue observed along-path work inside this outlet's
                            # unchanged share before starting a new entrance for it.
                            rank=-2.75
                        if choice is partial_resume_choice and verified_frontier_target_share:rank=-2.75
                        if choice is partial_resume_choice and positive_resume and retained_progress(resume)[0]>=6:
                            # Repair the already connected full point sequence before
                            # exploring a fresh entry. Learned proposals must not starve
                            # a route whose only remaining defect is interpolation.
                            rank=-3
                        if choice is near_choice:rank=-2.6
                        if relative_choices.get(id(choice),{}).get('reoriented_after_contact'):rank=-3.25
                        angular_retry=bool(keys[0]in angular_retry_entries.get(task,())
                            and(any(entry_rotation)or any(choice[2]))and services['choices'].get(keys[1],0)==0)
                        return (rank,relative_choices[id(choice)]['predicted_error_m'] if id(choice) in relative_choices else
                            (strategy_order or{}).get(choice[3],0)if id(choice)in learned_choices else 0,
                            0 if choice is partial_resume_choice else 1,0 if angular_retry else 1,
                            *[services[kind].get(key,0)for kind,key in zip(('entries','choices'),keys)])
                    # Keep a real safe prefix first, then try the new observed seed
                    # before zero-safe pending work and the ordinary service order.
                    choices.sort(key=service_priority)
                entry_hard_slot=None;entry_hard_choice=None
                if not learned_choices and entry_hard_candidate is not None and not entry_hard_served and entry_hard_candidate['attempt']['robot_id']==rid:
                    entry_attempt=entry_hard_candidate['attempt']
                    entry_hard_slot=next((c for c in choices if c is not partial_resume_choice and c[3]==entry_attempt['tool_symbol']
                        and not relative_choices.get(id(c),{}).get('reoriented_after_contact')),None)
                    if entry_hard_slot is not None:
                        entry_hard_choice=(np.asarray(entry_attempt['rail_controls_m']),entry_attempt['axial_roll_rad'],list(entry_attempt['world_tilt_rotvec_rad']),
                            entry_attempt['tool_symbol'],np.asarray(entry_attempt['seed_q7']),entry_attempt['continuous_branch_rank'])
                        anchor_choices[id(entry_hard_choice)]=(entry_hard_candidate['anchor'],entry_attempt['entry_source_u'],
                            entry_attempt['entry_direction_field'],entry_attempt['entry_world_rotation_offset_rad'])
                        choices=[entry_hard_choice,*[c for c in choices if c is not entry_hard_slot]]
                        if relative_choices:
                            choices.sort(key=lambda c:not relative_choices.get(id(c),{}).get('reoriented_after_contact',False))
                if entry_packet:
                    event('candidate_service_priority',task_id=task,robot_id=rid,
                        previous_entry_services=sum(services['entries'].values()),
                        pending_choices_retained=True,observed_partial_choice_retained_first=bool(choices)and choices[0]is partial_resume_choice,
                        new_point_seed_hint_prioritized=hint_choice is not None,
                        historical_entry_candidate_first=entry_hard_choice is not None,
                        selected_open_hard_uses_remaining_task_share=bool(entry_hard_choice is not None and entry_hard_open),
                        verified_frontier_uses_target_share=verified_frontier_target_share,
                        first_choice_service_counts=[service_priority(c)for c in choices[:24]])
                point_follow_seen=set()
                parked_turns=set(observed_turns.get(task,()))
                if entry_packet and choices:
                    from sdk_reach_envelope import screen_processing_choices
                    choices,screen=screen_processing_choices(choices,planner.generator.arm,rid,
                        bounds,source_points,SOURCE_POSITION_TOLERANCE_M)
                    target_budget['rail_reach_screen']=screen
                outlet_names=list(dict.fromkeys(c[3]for c in choices))if entry_packet else[]
                outlet_wall_s=max(0.,target_deadline-perf_counter())
                outlet_budgets={tool:dict(tool_symbol=tool,
                    allocated_wall_s=outlet_wall_s/len(outlet_names),
                    allocated_fresh_queries=max(0,target_query_end-fresh_queries)//len(outlet_names),
                    actual_wall_s=0.,actual_fresh_queries=0,actual_kinematic_attempts=0)for tool in outlet_names}
                target_budget['outlet_budgets']=list(outlet_budgets.values())
                if entry_packet:
                    event('entry_candidate_order',task_id=task,robot_id=rid,
                        candidate_count=len(choices),learned_candidate_count=len(learned_choices),first_candidates=[dict(
                            anchor_id=anchor_choices[id(c)][0]['anchor_id'],
                            anchor_tool_symbol=anchor_choices[id(c)][0]['tool_symbol'],
                            selected_outlet_source_u=anchor_choices[id(c)][1],
                            direction_field=anchor_choices[id(c)][2],
                            entry_rotation_offset_rad=anchor_choices[id(c)][3],
                            world_tilt_rotvec_rad=c[2],tool_symbol=c[3])for c in choices[:24]])
                pending_retry_choice=None;pending_retry_attempt=None
                for choice_index,choice in enumerate(choices):
                    finish_outlet_attempt()
                    entry_hard_run=choice is entry_hard_choice and not entry_hard_served
                    if entry_hard_run:entry_hard_served=True
                    learned_choice=learned_choices.get(id(choice))
                    learned_resume=None if learned_choice is None or learned_choice['resume']is None else learned_choice['resume']['attempt']
                    local_retry=choice is pending_retry_choice
                    option_resume=option_point_resumes.get(id(choice))
                    current_resume=learned_resume if learned_resume is not None else pending_retry_attempt if local_retry else entry_hard_candidate['attempt']if entry_hard_run else option_resume['attempt']if option_resume is not None else resume
                    entry_method_run=entry_hard_run or(local_retry and complete_hard_entry(current_resume))
                    resume_current=learned_resume is not None or local_retry or option_resume is not None or choice is partial_resume_choice or(entry_hard_run and complete_hard_entry(current_resume))
                    pending_retry_choice=None;pending_retry_attempt=None
                    # Preserve real work while unserved outlets keep their original share.
                    unserved_other_outlet=any(name!=choice[3]and row['actual_kinematic_attempts']==0
                        for name,row in outlet_budgets.items())
                    qualification_active=local_retry and not unserved_other_outlet
                    blocked_resume=bool(choice is partial_resume_choice and record['entry_search_domain']!='registered_axes'
                        and current_resume['status']=='geometry_guided_failure'
                        and not entry_partial(current_resume).get('complete')and entry_partial(current_resume).get('edges')
                        and entry_partial(current_resume)['fraction'][-1]>0.)
                    retained_candidate_task_share_active=(entry_hard_run and entry_hard_open)or blocked_resume or bool(choice is partial_resume_choice
                        and current_resume['status']=='search_pending'
                        and ((current_resume.get('entry_search_domain')=='registered_axes'
                            and (current_resume.get('failure')or{}).get('point_search_state'))
                            or (not entry_partial(current_resume).get('complete')and entry_partial(current_resume).get('edges')
                                and entry_partial(current_resume)['fraction'][-1]>0.)))
                    retained_candidate_task_share_active=retained_candidate_task_share_active and not unserved_other_outlet
                    retained_frontier_target_share_active=bool(choice is partial_resume_choice and verified_frontier_target_share)
                    rails,roll,tilt,tool,candidate_seed,branch_rank=choice
                    refinement_u=()
                    if not(budget_available()if local_retry or retained_candidate_task_share_active else target_budget_available()):break
                    outlet_budget=outlet_budgets.get(tool)
                    if not(qualification_active or retained_candidate_task_share_active or retained_frontier_target_share_active)and outlet_budget is not None and (outlet_budget['actual_wall_s']>=outlet_budget['allocated_wall_s']or
                        outlet_budget['actual_fresh_queries']>=outlet_budget['allocated_fresh_queries']):continue
                    if outlet_budget is not None:
                        active_outlet_budget=outlet_budget;outlet_started=perf_counter();outlet_query_start=fresh_queries
                        if retained_frontier_target_share_active:outlet_budget['resumed_verified_frontier_uses_target_share']=True
                    arm=planner.generator.arm(rid,tool)
                    arm=replace(arm,rail_bounds=tuple(bounds));planner.generator._arms[(rid,tool)]=arm
                    if np.any(candidate_seed[1:]<arm.limits_rad[:,0])or np.any(candidate_seed[1:]>arm.limits_rad[:,1]):continue
                    align=Rotation.align_vectors([oldarm.spray_axis],[arm.spray_axis])[0].as_matrix()
                    desired=Rotation.from_rotvec(tilt).as_matrix()@Rotation.from_rotvec(axis*roll).as_matrix()@oldR@align
                    offset=Rotation.from_matrix(desired@arm.tool(candidate_seed)[:3,:3].T).as_rotvec()
                    rails=np.clip(rails,*control_bounds)
                    field=None
                    if args.follow_reference_orientation:
                        local_roll=Rotation.from_rotvec(oldarm.spray_axis*roll).as_matrix()
                        field=dict(source_u=old_progress.tolist(),rotations_world=(
                            Rotation.from_rotvec(tilt).as_matrix()@old_rotations@local_roll@align).tolist(),
                            reference_kind='historical_native_tool_pose_field')
                    entry_choice=anchor_choices.get(id(choice));reverse_search=False
                    if entry_choice:
                        anchor,entry_u,direction_field,entry_rotation_offset=entry_choice
                        entry_R=Rotation.from_rotvec(entry_rotation_offset).as_matrix()@np.asarray(anchor['tool_rotation_world'])
                        old_entry_R=Slerp(old_progress,Rotation.from_matrix(old_rotations))([entry_u]).as_matrix()[0]
                        desired=entry_R
                        offset=Rotation.from_matrix(desired@arm.tool(candidate_seed)[:3,:3].T).as_rotvec()
                        field_progress=old_progress
                        if direction_field.startswith('entry_blended_historical_field_'):
                            extent=float(direction_field.rsplit('_',1)[-1])
                            field_progress=np.unique(np.r_[old_progress,np.linspace(0.,1.,65),entry_u])
                            reference_rotations=Slerp(old_progress,Rotation.from_matrix(old_rotations))(field_progress).as_matrix()
                            transition=np.clip(np.abs(field_progress-entry_u)/extent,0.,1.)
                            correction_weight=1.-transition**3*(10.-15.*transition+6.*transition**2)
                            correction=Rotation.from_matrix(entry_R@old_entry_R.T).as_rotvec()
                            entry_rotations=Rotation.from_rotvec(correction_weight[:,None]*correction[None,:]).as_matrix()@reference_rotations
                        else:
                            entry_rotations=(entry_R@old_entry_R.T@old_rotations
                                if direction_field=='entry_relative_historical_field'or direction_field.startswith('entry_shape:')else
                                np.repeat(entry_R[None,:,:],len(old_progress),axis=0))
                        distances=np.abs(field_progress-entry_u)
                        entry_rotations=Rotation.from_rotvec(distances[:,None]*np.asarray(tilt)[None,:]).as_matrix()@entry_rotations
                        field=dict(source_u=field_progress.tolist(),rotations_world=entry_rotations.tolist(),
                            reference_kind=direction_field+'_with_entry_fixed_orientation_adjustment')
                        reverse_search=entry_u==1.
                    selection=dict(robot_id=rid,tool_symbol=tool,rail_controls_m=rails.tolist(),axial_roll_rad=roll,
                        world_tilt_rotvec_rad=tilt,seed_q7=candidate_seed.tolist(),
                        source_axis_error_deg=float(np.degrees(np.arccos(np.clip(np.dot(desired@arm.spray_axis,axis),-1.,1.)))),
                        source_axis_is_search_prior_not_acceptance_constraint=True,
                        source_axis_reference_kind=prior_kind,refinement_source_u=list(refinement_u),
                        orientation_field_followed=bool(field)and not args.entry_point_only,
                        point_only_redundant_follow=args.entry_point_only,continuous_branch_rank=branch_rank,
                        retained_candidate_task_share_active=retained_candidate_task_share_active)
                    if option_resume is not None:selection['unfinished_point_option_source']=option_resume['source']
                    if entry_choice:selection.update(entry_anchor_id=anchor['anchor_id'],entry_source_u=entry_u,
                        entry_anchor_tool_symbol=anchor['tool_symbol'],outlet_reselected_from_anchor=tool!=anchor['tool_symbol'],
                        entry_direction_field=direction_field,ik_reverse_search=reverse_search,
                        entry_world_rotation_offset_rad=entry_rotation_offset)
                    if learned_choice is not None:
                        selection.update(entry_search_domain='learned_shape',learned_entry_proposal=learned_choice['proposal'],
                            learned_entry_source=learned_choice['source'])
                    entry_follow=None;independent_entry_search=False;blocked_entry=None;blocked_entry_source=None;blocked_entry_repairs=None;resolved_anchor=False
                    if args.entry_point_only:
                        if not entry_choice:continue
                        choice_key=exact_choice_key(rid,tool,candidate_seed,rails,roll,tilt,direction_field,
                            entry_rotation_offset,branch_rank,entry_u)
                        refinement_u=tuple(sorted(set(refinements.get(task,{}).get(choice_key,[])[-8:])))
                        selection['refinement_source_u']=list(refinement_u)
                        # These rotations change the actual soft direction field.
                        # Omitting them silently discarded distinct geometric
                        # candidates with the same entry and rail controls.
                        edge_recompute=failed_dense_edge_endpoint(current_resume)if resume_current else()
                        edge_feedback=(current_resume.get('failure')or{}).get('joint_edge')if resume_current else None
                        edge_retry=bool(edge_feedback is not None and edge_feedback['source_progress_stalled']and edge_recompute)
                        # Different source progress or exact seed is a distinct
                        # inverse/continuation problem even on the same anchor.
                        point_key=(choice_key,refinement_u,
                            json.dumps(edge_feedback,sort_keys=True,separators=(',',':'))if edge_retry else None)
                        if not entry_method_run:
                            if point_key in point_follow_seen:continue
                            point_follow_seen.add(point_key)
                        source=source_for(rid,tool,bounds)
                        if active_outlet_budget is not None:active_outlet_budget['actual_kinematic_attempts']+=1
                        def contact_constraints(witness,local_limits):
                            if not budget_available():return dict(status='contact_diagnostic_budget_pending')
                            # A seed may orient a zero-distance pair only after
                            # the existing full-state callback actually passes it.
                            observe(source,np.asarray(candidate_seed,float))
                            valid=[row for row in observed.values()if row['valid']
                                and row['robot_id']==source.robot_id and row['tool_symbol']==source.tool_id
                                and row['physical_scene']==source.context.scene_hash]
                            return point_contact_callback(source,witness,valid,limits=local_limits,
                                observation_file=out/'body_self_observations.jsonl',
                                diagnostic_file=out/'point_pair_diagnostics.jsonl',
                                budget_available=budget_available,on_query=account_pair_query)
                        resolved_anchor=bool(anchor.get('exact_anchor_reconnected_from_current_paths'))
                        anchor_input=(Path(anchor['source_history']['output'])/'process_modes.json'
                            if resolved_anchor else args.entry_corridor_input)
                        anchor_reference=dict(input=str(anchor_input),anchor_id=anchor['anchor_id'],
                            anchor_q7=anchor['q7'],anchor_tool_symbol=anchor['tool_symbol'],
                            initial_air_path_sha256=sha256(json.dumps(anchor['initial_air_path'],sort_keys=True,
                                separators=(',',':')).encode()).hexdigest(),initial_prefix_current_sampling_verified=False)
                        if resolved_anchor:anchor_reference.update(history_entry_source=anchor['source_history'],
                            current_initial_path_source_packet=str(args.entry_corridor_input),exact_anchor_reconnected_from_current_paths=True)
                        # The saved branch owns its seed domain. A newly connected
                        # entrance cannot replace the registered-axis search in flight.
                        registered_resume=learned_choice is None and resume_current and current_resume.get('entry_search_domain')=='registered_axes'
                        independent_entry_search=registered_resume or (
                            (record['entry_search_domain']=='registered_axes' or id(choice) in relative_choices) and
                            not entry_method_run and learned_choice is None and choice is not near_choice)
                        if independent_entry_search:
                            selection['stationary_rail_initialization']=dict(
                                analytic_projection_m=float(np.clip(centered,*control_bounds)),
                                selected_controls_m=rails.tolist(),
                                analytic_projection_used=bool(np.max(np.abs(rails-np.clip(centered,*control_bounds)))<1e-12),
                                projection_source='current_curve_centroid_and_registered_rail_direction',
                                human_rail_answer_used=False,whole_state_accepted=False)
                        if registered_resume or blocked_resume:
                            blocked_entry=entry_partial(current_resume)or None
                            if blocked_entry is not None:
                                blocked_entry_source=current_resume.get('entry_continuation_source')or dict(
                                    preferred_sources[task],diagnostic_only=True)
                            blocked_entry_repairs=current_resume.get('entry_contact_repairs')
                        if blocked_resume:
                            record['entry_search_domain']='registered_axes';independent_entry_search=True
                        if (entry_method_run or learned_choice is not None)and resume_current and 'point_follow_orientation_profile'in current_resume:
                            field=current_resume['point_follow_orientation_profile']
                        if not independent_entry_search:
                            def entry_progress(done,total,fraction):
                                if (active_outlet_budget is None or resume_current or qualification_active
                                        or retained_candidate_task_share_active or retained_frontier_target_share_active):
                                    return
                                reserve_entry_tail(outlet_budgets,tool,done,total,fraction,
                                    active_outlet_budget['actual_fresh_queries']+fresh_queries-outlet_query_start,
                                    active_outlet_budget['actual_wall_s']+perf_counter()-outlet_started)
                            entry_follow=planner.generate_entry_follow(task,rid,tool,anchor,entry_u,rails,
                                entry_progress=entry_progress,
                                anchor_input=anchor_input,
                                profile_id=packet['profile_id'],physical_scene=source.context.scene_hash,
                                initial_q7=packet['profile']['robots'][rid]['initial_q7'],
                                initial_tool_symbol=packet['profile']['robots'][rid]['source_initial_tool_symbol'],
                                validity_callback=lambda q:observe(source,q),budget_available=budget_available,
                                contact_constraints_callback=contact_constraints if point_contact_callback is not None else None,
                                repair_nullspace=args.point_nullspace_repair,orientation_profile=field,
                                work_states=entry_work_states,hard_predecessor_only=entry_method_run,
                                search_provenance=dict(process_modes_file=str(out/'process_modes.json'),
                                    observation_file=str(out/'body_self_observations.jsonl'),
                                    historical_entry_source=entry_hard_candidate['source']if entry_method_run else None),
                                edge_callback=lambda a,b,saved:check_corridor_edge(source,arm,a,b,'closed_gun_entry',
                                    budget_available,from_known_initial_component=True,anchor_source=anchor_reference,saved_state=saved),
                                saved_state=entry_hard_candidate['work']if entry_hard_run else
                                    entry_partial(current_resume)if resume_current and entry_partial(current_resume)else None,
                                air_entry_path=(learned_choice['path']if learned_choice is not None else entry_hard_candidate['work'].get('air_entry_path')if entry_hard_run else
                                    entry_partial(current_resume).get('air_entry_path')if resume_current else None))
                            for path in entry_follow['qualified_edges']:entry_air_paths[path['air_path_id']]=path
                            event('entry_continuation_progress',task_id=task,robot_id=rid,tool=tool,
                                status=entry_follow['status'],fraction=entry_follow['work_state']['fraction'][-1],
                                qualified_edge_count=len(entry_follow['qualified_edges']),
                                saved_work_state_reused=resume_current and bool(entry_partial(current_resume)))
                            if entry_follow['status']!='entry_complete':
                                work=entry_follow['work_state']
                                if (learned_choice is None and not entry_method_run and entry_follow['status']=='geometry_guided_failure'and choice is partial_resume_choice
                                        and work['edges']and work['fraction'][-1]>0.):
                                    blocked_entry=work;blocked_entry_repairs=entry_follow['contact_repairs'];independent_entry_search=True
                                    blocked_entry_source=dict(output=str(out),observation_file=str(out/'body_self_observations.jsonl'),
                                        prior_history=preferred_sources.get(task),reason=entry_follow['reason'],diagnostic_only=True)
                                    record['entry_search_domain']='registered_axes';entry_follow=None
                                else:
                                    attempt=dict(selection,status=entry_follow['status'],
                                        failure=dict(reason=entry_follow['reason'],entry_phase=True),
                                        entry_continuation=work,entry_contact_repairs=entry_follow['contact_repairs'])
                                    if entry_method_run:attempt['entry_continuation_source']=entry_hard_candidate['source']
                                    record['attempts'].append(attempt);save();continue
                        if independent_entry_search:
                            hint=request.get('independent_point_seed')
                            if hint is not None and(hint['robot_id']!=rid or hint['tool_symbol']!=tool or hint['entry_source_u']!=entry_u):hint=None
                            used_hint=(hint is not None and anchor['anchor_id']==hint_entry_anchor_id
                                and not registered_resume and blocked_entry is None)
                            if used_hint and(hint['profile_id']!=packet['profile_id']or hint['physical_scene']!=source.context.scene_hash
                                    or hint['source_task_reference']!=old['source_task_reference']):
                                raise ValueError('Independent point seed differs from the current task/physical binding')
                            point_seed=np.asarray(current_resume['point_follow_seed_q7']if registered_resume else
                                blocked_entry['q7'][-1]if blocked_entry is not None else hint['q7']if used_hint else anchor['q7'],float)
                            if id(choice) in relative_choices and not registered_resume and blocked_entry is None and not used_hint:
                                point_seed=np.asarray(relative_choices[id(choice)]['q7'],float)
                                selection['relative_seed']=relative_choices[id(choice)]
                            if registered_resume:
                                field=current_resume['point_follow_orientation_profile']
                                if current_resume.get('relative_seed'):selection['relative_seed']=current_resume['relative_seed']
                            selection.update(entry_search_domain='registered_axes',point_follow_seed_q7=point_seed.tolist(),
                                point_follow_orientation_profile=field)
                            if used_hint:selection['point_follow_seed_source']=hint
                            elif registered_resume and current_resume.get('point_follow_seed_source'):
                                selection['point_follow_seed_source']=current_resume['point_follow_seed_source']
                            fixed_entry=None
                        else:
                            point_seed=fixed_entry=np.asarray(entry_follow['work_state']['q7'][-1])
                            if learned_choice is not None:
                                selection.update(point_follow_from_learned_entry=True,point_follow_seed_q7=point_seed.tolist(),
                                    point_follow_orientation_profile=field,entry_continuation=entry_follow['work_state'])
                            if entry_method_run or (learned_choice is None and
                                    complete_hard_entry(dict(entry_continuation=entry_follow['work_state']))):
                                selection.update(point_follow_from_hard_entry=True,point_follow_seed_q7=point_seed.tolist(),
                                    point_follow_orientation_profile=field,entry_continuation=entry_follow['work_state'])
                                if entry_method_run:
                                    selection['entry_continuation_source']=entry_hard_candidate['source']
                                method_point_key=(*point_key,'verified_hard_entry_fixed_point_follow',tuple(point_seed))
                                if method_point_key in point_follow_seen:continue
                                point_follow_seen.add(method_point_key)
                        saved_point_partial=point_partial(current_resume)if resume_current else{}
                        if saved_point_partial.get('q7'):
                            donor=(resume.get('_resume_point_candidates')if resume is not None and not saved_point_partial.get('ordinary_branch_work')
                                and point_workflow_key(current_resume)==point_workflow_key(resume)else None)
                            if donor is not None:
                                # Historical nodes are candidates for the original current FK/whole-state gate.
                                selection['historical_point_candidate_sources']=[row for row in donor['historical_node_sources']
                                    if row['source_u']not in saved_point_partial['source_u']]
                                resume_points=dict(zip(donor['source_u'],donor['q7']))
                                resume_points.update(zip(saved_point_partial['source_u'],saved_point_partial['q7']))
                                progress=sorted(resume_points)
                                saved_point_partial=dict(saved_point_partial,source_u=progress,
                                    q7=[resume_points[value]for value in progress])
                        else:saved_point_partial=None
                        if saved_point_partial is not None and resume_current:
                            saved_branch_binding=(point_partial(current_resume).get('branch_search_progress')or{}).get('binding')
                            if (saved_branch_binding is not None and saved_branch_binding['point_context']==dict(
                                    profile_id=packet['profile_id'],physical_scene=source.context.scene_hash,
                                    exact_point_follow_choice=choice_key)):
                                # This exact work owns its canonical soft field. Reconstructing it
                                # from a newer entry-pose prior can change floats without changing the choice.
                                field=json.loads(json.dumps(saved_branch_binding['orientation_profile']))
                                if 'point_follow_orientation_profile'in selection:
                                    selection['point_follow_orientation_profile']=field
                                restored_source=(dict(output=str(out),source_attempt_index=len(record['attempts'])-1)
                                    if local_retry else entry_hard_candidate['source']if entry_method_run else preferred_sources[task])
                                restored_field=dict(source=restored_source,
                                    owner='point_partial.branch_search_progress.binding.orientation_profile',
                                    profile_sha256=sha256(json.dumps(field,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                                    strict_execution_binding_guard_unchanged=True)
                                selection['restored_point_follow_orientation_prior']=restored_field
                                event('point_follow_orientation_prior_restored',task_id=task,robot_id=rid,tool=tool,
                                    **restored_field)
                            saved_point_partial=dict(saved_point_partial,
                                ordinary_branch_terminals=current_resume.get('_closed_ordinary_branch_work',[]))
                        saved_repair=current_resume.get('trajectory_repair')if resume_current else None
                        dense_resume=bool(resume_current and trajectory_model_factory is not None
                            and mode_strategy is not None and hasattr(mode_strategy,'propose_entry_paths')
                            and observed_point_prefix(current_resume,source.context.scene_hash)
                            and saved_point_partial and min(saved_point_partial['source_u'])==0.
                            and max(saved_point_partial['source_u'])==1.
                            and(saved_repair is not None or(current_resume.get('failure')or{}).get('joint_edge')))
                        if dense_resume:
                            payload=dict(status='proposed',task_id=task,robot_id=rid,tool_id=tool,
                                reference_revision=current_resume['point_proposal']['reference_revision'],
                                q=tuple(tuple(v)for v in saved_point_partial['q7']),
                                source_u=tuple(saved_point_partial['source_u']),t_s=tuple(saved_point_partial['time_s']),
                                targets_m=(),metadata=dict(resumed_verified_point_proposal=True,
                                    source_candidate_id=current_resume['point_proposal']['candidate_id']),failure=None)
                            route=ProposedCurveRoute(candidate_id=fingerprint(payload),**payload)
                            event('verified_point_proposal_resumed_for_window_repair',task_id=task,robot_id=rid,
                                pending_repair_rounds=len((saved_repair or{}).get('state',{}).get('history',[])))
                        else:
                            credit = None
                            if not resume_current and active_outlet_budget is not None:
                                transfer=selection.get('relative_seed')
                                if transfer is not None or choice is near_choice or (entry_follow is not None
                                        and entry_follow['status']=='entry_complete'):
                                    def credit(done,total):
                                        if transfer and transfer.get('projected_from_robot'):
                                            outlet_budget['transfer_progress']=(done,total)
                                        reserve_nearby_follow(outlet_budgets,tool,done,total,
                                            outlet_budget['actual_fresh_queries']+fresh_queries-outlet_query_start,
                                            outlet_budget['actual_wall_s']+perf_counter()-outlet_started,
                                            transfer=transfer)
                                elif record.get('target_first') and independent_entry_search:
                                    def credit(done,total):
                                        lend_unused_queries(outlet_budgets,tool,done,total,
                                            outlet_budget['actual_fresh_queries']+fresh_queries-outlet_query_start)
                            transverse=False
                            after_screen=False
                            facing=bool(record.get('target_first') and independent_entry_search)
                            if resume_current:
                                facing=current_resume.get('try_facing_seed',facing)
                            if not resume_current and fixed_entry is None and not refinement_u and not edge_recompute:
                                turn=parked_turn_key(selection,packet['profile']['robots'][rid]['initial_q7']) if independent_entry_search else None
                                facing=facing or (turn is not None and turn not in parked_turns)
                                group=(task,rid,tool,entry_u)
                                transverse=turn is not None and group not in screened_entries
                                after_screen=transverse and group[:3] not in failed_entries
                                key=entry_ik_key(task,source.context.scene_hash,planner.curves[task].reference_revision,
                                    selection,rails,[bool(independent_entry_search),facing,transverse,after_screen,
                                    bool(args.point_nullspace_repair),bool(args.point_branch_backtracking)])
                                if key in closed_starts:
                                    if active_outlet_budget is not None:active_outlet_budget['actual_kinematic_attempts']-=1
                                    record['skipped_exact_entry_misses']=record.get('skipped_exact_entry_misses',0)+1
                                    continue
                                if key:selection['entry_ik_key']=key
                            selection['try_facing_seed']=facing
                            if transverse:screened_entries.add(group)
                            route=planner.generate_point_follow(task,rid,tool,point_seed,rails,seed_progress=entry_u,
                                try_transverse_entry=transverse,transverse_after_screen=after_screen,
                                projected_entry=bool(not resume_current and selection.get('relative_seed',{}).get('projected_from_robot')),
                                interval_model=(lambda:trajectory_model_factory(source)) if trajectory_model_factory is not None else None,
                                try_facing_seed=facing,
                                point_progress=credit,
                                orientation_profile=field,validity_callback=lambda q:observe(source,q),
                                repair_nullspace=args.point_nullspace_repair,
                                backtrack_branches=args.point_branch_backtracking,
                                global_entry_search=independent_entry_search,fixed_entry_q=fixed_entry,
                                entry_direction=(entry_follow['work_state'].get('contact_direction')
                                    if entry_follow is not None and fixed_entry is not None else None),
                                required_progress_u=refinement_u,
                                recompute_saved_source_u=edge_recompute,
                                saved_partial=saved_point_partial,
                                saved_search_state=((current_resume.get('failure')or{}).get('point_search_state')
                                    if resume_current else None),
                                point_search_context=dict(profile_id=packet['profile_id'],physical_scene=source.context.scene_hash,
                                    exact_point_follow_choice=choice_key),
                                observed_failure_seed=(point_failure_seed(current_resume,task,
                                    target_source_u=edge_recompute[0]if edge_retry else None,
                                    local_source=dict(output=str(out),source_attempt_index=len(record['attempts'])-1,
                                        observation_file=str(out/'body_self_observations.jsonl'))if local_retry else
                                        entry_hard_candidate['source']if entry_method_run else option_resume['source']if option_resume is not None else None)
                                    if resume_current and(not local_retry or edge_retry)else None),
                                contact_constraints_callback=contact_constraints if point_contact_callback is not None else None,
                                budget_available=budget_available,search_provenance=dict(
                                    process_modes_file=str(out/'process_modes.json'),observation_file=str(out/'body_self_observations.jsonl'),
                                    point_workflow=point_workflow_key(selection)))
                        if resume_current:
                            event('point_follow_prefix_resumed',task_id=task,robot_id=rid,tool=tool,local_refinement_retry=local_retry,
                                saved_nodes=route.metadata.get('saved_partial_node_count',0),
                                reused_prefix_nodes=route.metadata.get('resumed_point_prefix_node_count',0),
                                revalidated_suffix_source_u=route.metadata.get('revalidated_saved_suffix_source_u',[]),
                                recompute_requested_source_u=route.metadata.get('recompute_saved_source_u',[]),
                                recomputed_saved_source_u=route.metadata.get('recomputed_saved_source_u',[]),
                                resumed_search_source_u=route.metadata.get('resumed_point_search_source_u'),
                                search_initialization=route.metadata.get('point_search_initialization'),
                                invalid_search_q_not_inherited_as_safe_node=route.metadata.get('invalid_search_q_not_inherited_as_safe_node',False),
                                full_dense_verification_still_required=True)
                    else:
                        if active_outlet_budget is not None:active_outlet_budget['actual_kinematic_attempts']+=1
                        route=planner.generate(task,rid,tool,candidate_seed,rails,offset,orientation_profile=field,
                            solution_rank=branch_rank,reverse_search=reverse_search,
                            seed_progress=entry_u if entry_choice else None)
                    attempt=dict(selection,status=route.status,failure=route.failure)
                    if args.entry_point_only:
                        remember_entry_feedback(task,attempt,failed_entries,screened_entries)
                    if selection.get('try_facing_seed') and any(
                            t.get('kind')=='target_facing'
                            for t in (route.failure or{}).get('analytic_entry_initializations',[])):
                        parked_turns.add((rid,tool,entry_u))
                    if route.metadata.get('process_tangent_search'):
                        attempt['process_tangent_search']=route.metadata['process_tangent_search']
                    if route.metadata.get('point_predecessor_qp_actions'):
                        attempt['point_predecessor_qp_actions']=route.metadata['point_predecessor_qp_actions']
                    if route.metadata.get('ordinary_branch_terminals'):
                        attempt['ordinary_branch_terminals']=route.metadata['ordinary_branch_terminals']
                    if entry_follow is not None:attempt.update(entry_continuation=entry_follow['work_state'],
                        entry_contact_repairs=entry_follow['contact_repairs'])
                    elif blocked_entry is not None:attempt.update(entry_continuation=blocked_entry,
                        entry_contact_repairs=blocked_entry_repairs,entry_continuation_source=blocked_entry_source)
                    record['attempts'].append(attempt)
                    if route.status!='proposed':
                        if args.entry_point_only:
                            if route.failure and 'source_u' in route.failure:
                                record['failed_progress_memory'].append(route.failure['source_u'])
                            event('point_follow_candidate',task_id=task,robot_id=rid,tool=tool,
                                status=route.status,failure=route.failure)
                            point_refinement=(route.failure or{}).get('point_refinement')
                            if (route.status=='geometry_guided_failure'and point_refinement is not None
                                    and perf_counter()<task_deadline
                                    and fresh_queries-query_start<args.maximum_queries_per_task):
                                values=refinements.setdefault(task,{}).setdefault(choice_key,[])
                                midpoint=point_refinement['source_u']
                                if midpoint not in values:
                                    values.append(midpoint);save()
                                    choices.insert(choice_index+1,choice)
                                    pending_retry_choice=choice;pending_retry_attempt=attempt
                                    event('local_point_refinement_retry_queued',task_id=task,robot_id=rid,tool=tool,
                                        source_u=midpoint,source_attempt_index=len(record['attempts'])-1,
                                        remaining_wall_s=max(0.,task_deadline-perf_counter()),
                                        remaining_fresh_queries=max(0,args.maximum_queries_per_task-(fresh_queries-query_start)),
                                        task_deadline_reset=False,fresh_query_counter_reset=False)
                        continue
                    proposal_key=(rid,tool,tuple(tuple(row)for row in route.q))
                    if proposal_key in seen_process_states:
                        attempt['status']='duplicate_process_proposal';continue
                    seen_process_states.add(proposal_key)
                    if args.entry_point_only:
                        # Persist the actual point-level output before dense
                        # checking. No edge, entry or exit acceptance is implied.
                        attempt['point_proposal']=dict(candidate_id=route.candidate_id,
                            q7=[list(row)for row in route.q],source_u=list(route.source_u),
                            time_s=list(route.t_s),entry_source_u=entry_u,
                            reference_revision=route.reference_revision,
                            geometry_checked_nodes_only=True,dense_verification_complete=False,
                            initial_anchor_connection_verified=False,original_process_order_preserved=True)
                        save()
                        qualification_active=True
                        attempt['qualification_budget']=dict(scope='remaining_original_task_generation_budget',
                            remaining_wall_s=max(0.,task_deadline-perf_counter()),
                            remaining_fresh_queries=max(0,args.maximum_queries_per_task-(fresh_queries-query_start)),
                            task_deadline_reset=False,fresh_query_counter_reset=False)
                        event('point_proposal_saved',task_id=task,robot_id=rid,tool=tool,
                            nodes=len(route.q),qualification_budget=attempt['qualification_budget'],
                            dense_and_entry_exit_acceptance_pending=True)
                    source=source_for(rid,tool,bounds)
                    q=np.asarray(route.q);times=np.asarray(route.t_s);u=np.asarray(route.source_u);curve=planner.curves[task]
                    if entry_choice:endpoint_index=int(np.argmin(np.abs(u-entry_u)))
                    if entry_choice and entry_follow is None and not independent_entry_search:
                        # Keep a physically identical known entry when its virtual
                        # point already meets the original trajectory tolerance.
                        sampled_entry_u=float(u[endpoint_index])
                        p=arm.process_point(candidate_seed)[0]
                        if (process_tracking(curve,sampled_entry_u,p)['position_admitted']
                                and np.max(np.abs(candidate_seed[1:]-q[endpoint_index,1:]))<.1):
                            q[endpoint_index]=candidate_seed
                            delta=np.abs(np.diff(q,axis=0));radii=_tcp_axis_radii(arm)
                            durations=1.05*np.maximum.reduce((np.full(len(delta),.001),
                                delta[:,0]/planner.rail_speed,np.max(delta[:,1:]/planner.velocity_limits,axis=1),
                                (delta[:,0]+delta[:,1:]@radii)/planner.process_speed))
                            times=np.r_[0.,np.cumsum(durations)]
                            attempt['exact_initial_component_anchor_retained']=True
                    source_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve.source_points_m,axis=0),axis=1))]
                    new_refinement=None
                    def verify_process(states,window=None,retime=False):
                        states=np.asarray(states,float)
                        durations=np.diff(times)
                        if retime:
                            delta=np.abs(np.diff(states,axis=0));radii=_tcp_axis_radii(arm)
                            durations=1.05*np.maximum.reduce((np.full(len(delta),.001),delta[:,0]/planner.rail_speed,
                                np.max(delta[:,1:]/planner.velocity_limits,axis=1),
                                (delta[:,0]+delta[:,1:]@radii)/planner.process_speed))
                        current_times=np.r_[0.,np.cumsum(durations)]
                        checks=[];sample_observations=[];failure=None;body_failures=[];maximum_error=0.;max_fitted=0.;samples=[]
                        for j,(a,b)in enumerate(zip(states,states[1:])):
                            dt=durations[j];d=np.abs(b-a)
                            count=max(1,ceil(dt/.025),ceil(d[0]/.004),ceil(float(d[1:].max())/.01))
                            samples.extend((j,k/count)for k in range(count))
                        samples.append((len(states)-2,1.))
                        priority_indices=[0,len(samples)-1,len(samples)//2]
                        for failed_u in refinement_u:
                            nearest=min(range(len(samples)),key=lambda i:abs(u[samples[i][0]]+samples[i][1]*(u[samples[i][0]+1]-u[samples[i][0]])-failed_u))
                            priority_indices.insert(0,nearest)
                        if window is not None:
                            priority_indices=[i for i,(j,a)in enumerate(samples)if window[0]-1<=j<=window[1]+1]
                        local_samples=set(priority_indices)if window is not None else set()
                        priority=list(dict.fromkeys([*priority_indices,*range(len(samples))]))
                        for sample_index in priority:
                            if not budget_available():
                                failure=failure or dict(reason='search_budget_pending',checked=len(checks),required=len(samples));break
                            j,alpha=samples[sample_index];state=states[j]+alpha*(states[j+1]-states[j]);progress=u[j]+alpha*(u[j+1]-u[j])
                            point=arm.process_point(state)[0]
                            tracking=process_tracking(curve,progress,point)
                            error=tracking['original_error_m'];fitted=tracking['fitted_error_m']
                            maximum_error=max(maximum_error,error);max_fitted=max(max_fitted,fitted)
                            if not tracking['position_admitted']:
                                failure=dict(reason='interpolated_position',segment=j,alpha=float(alpha),source_u=float(progress),original_error_m=error,fitted_error_m=fitted);break
                            observation=observe(source,state);checks.append(observation.get('observation_id'))
                            sample_observations.append(dict(segment=j,alpha=alpha,observation_id=observation.get('observation_id')))
                            if not observation['valid']:
                                arc_halves=np.diff(np.interp([u[j],progress,u[j+1]],curve.source_progress,source_arc))
                                below_resolution=bool(0.<alpha<1. and np.min(arc_halves)<.0005)
                                body_failure=dict(reason=observation.get('reason','body_or_self_clearance'),source_u=float(progress),
                                    observation=observation,joint_edge=dict(segment=j,alpha=float(alpha),source_u=u[j:j+2].tolist(),
                                        q7=states[j:j+2].tolist(),time_s=current_times[j:j+2].tolist(),profile_id=packet['profile_id'],
                                        physical_scene=source.context.scene_hash,robot_id=rid,tool_symbol=tool,
                                        source_arc_halves_m=arc_halves.tolist(),source_refinement_resolution_m=.0005,
                                        source_progress_stall_reason='source_arc_below_point_refinement_resolution'if below_resolution else
                                            ('source_u_already_sampled'if progress in u else None),
                                        source_progress_stalled=bool(progress in u or below_resolution)))
                                if body_failure['reason']!='body_or_self_clearance':
                                    failure=body_failure;break
                                body_failures.append(body_failure)
                                if failure is None:failure=body_failure
                                # Once a real local defect is known, collect the
                                # other actual violations in this same window.
                                # Outside it, the first new defect expands the
                                # next optimization window. No unchecked state
                                # receives an acceptance claim.
                                if window is None or sample_index not in local_samples:break
                        if failure is not None and failure['reason']=='body_or_self_clearance':
                            failure=dict(failure,additional_failures=body_failures[1:])
                        return dict(status='passed'if failure is None else'pending'if failure['reason']=='search_budget_pending'else'failed',
                            verification_policy=POSITION_POLICY,source_position_tolerance_m=SOURCE_POSITION_TOLERANCE_M,
                            fitted_error_is_diagnostic_only=True,observed_violation_count=len(body_failures),
                            trajectory_coverage_complete=len(checks)==len(samples),
                            failure=failure,checks=checks,process_sample_observations=sample_observations,required_samples=len(samples),
                            maximum_original_error_m=maximum_error,maximum_fitted_error_m=max_fitted,time_s=current_times.tolist())
                    saved_repair=current_resume.get('trajectory_repair')if resume_current else None
                    verified=verify_process(q)
                    repair_eligible=(trajectory_model_factory is not None and mode_strategy is not None
                        and hasattr(mode_strategy,'propose_entry_paths')and args.entry_point_only
                        and(saved_repair is not None or(verified.get('failure')or{}).get('joint_edge')))
                    if repair_eligible:
                        from witness_trajectory_repair import refine_trajectory
                        original_point_proposal=dict(attempt['point_proposal'])
                        # Pin the exact verified gun-off entry: adjacent changes cannot
                        # invalidate a previously established entry endpoint.
                        fixed_nodes=([int(np.argmin(np.abs(u-entry_u)))]if entry_follow is not None else[])
                        binding=dict(profile_id=packet['profile_id'],physical_scene=source.context.scene_hash,
                            robot_id=rid,tool_symbol=tool,source_revision=route.reference_revision,
                            fixed_entry_nodes=fixed_nodes,method='measured_witness_joint_window/v1')
                        def diagnose_site(states,j,alpha):
                            witness=observe(source,states[j]+alpha*(states[j+1]-states[j]))
                            feedback=contact_constraints(witness,source.limits)
                            if not budget_available()or feedback.get('status')=='contact_diagnostic_budget_pending':
                                return dict(status='pending',models=[])
                            return dict(status='complete',models=feedback.get('models',[]))
                        kwargs=trajectory_model_factory(source)
                        if saved_repair is not None:
                            binding=saved_repair['state']['binding']
                            expected=dict(profile_id=packet['profile_id'],physical_scene=source.context.scene_hash,
                                robot_id=rid,tool_symbol=tool,source_revision=route.reference_revision,
                                fixed_entry_nodes=fixed_nodes,method='measured_witness_joint_window/v1')
                            if binding!=expected:raise ValueError('Saved window repair belongs to different execution conditions')
                        outcome=refine_trajectory(q,u.tolist(),verified['failure'],binding,
                            diagnose_site=diagnose_site,validate_trajectory=lambda states,window:verify_process(states,window,retime=True),
                            budget_available=budget_available,state=saved_repair['state']if saved_repair else None,
                            fixed_node_indices=fixed_nodes,on_progress=lambda **kw:event('witness_window_optimization',task_id=task,robot_id=rid,tool=tool,**kw),**kwargs)
                        attempt['trajectory_repair']=outcome
                        event('witness_window_repair',task_id=task,robot_id=rid,tool=tool,status=outcome['status'],
                            completed_rounds=len(outcome['state']['history']),new_geometry_required_for_acceptance=True)
                        if outcome['status']=='passed':
                            verified=outcome['verification'];q=np.asarray(outcome['state']['search_q']);times=np.asarray(verified['time_s'])
                            meta=dict(route.metadata,trajectory_repair=dict(method=binding['method'],
                                original_candidate_id=original_point_proposal['candidate_id'],rounds=len(outcome['state']['history'])))
                            route=replace(route,q=tuple(tuple(v)for v in q),t_s=tuple(times),metadata=meta)
                            payload=route.to_dict();payload.pop('candidate_id');route=replace(route,candidate_id=fingerprint(payload))
                            attempt['point_proposal']=dict(original_point_proposal,candidate_id=route.candidate_id,q7=q.tolist(),
                                time_s=times.tolist(),dense_verification_complete=True)
                        else:
                            # Search q is unaccepted and is saved only inside the optimizer.
                            # Keep the original valid node set as the next action's base.
                            verified=dict(verified,failure=dict(reason='search_budget_pending'if outcome['status']=='pending'
                                else'trajectory_window_repair_'+outcome['status']))
                    checks=verified['checks'];process_sample_observations=verified['process_sample_observations']
                    failure=verified['failure'];samples=range(verified['required_samples'])
                    maximum_error=verified['maximum_original_error_m'];max_fitted=verified['maximum_fitted_error_m']
                    attempt.update(status='body_self_process_passed'if failure is None else'process_not_accepted',failure=failure,
                        checked_samples=len(checks),required_samples=len(samples),maximum_original_error_m=maximum_error)
                    if failure is not None:
                        if 'source_u'in failure:record['failed_progress_memory'].append(failure['source_u'])
                        if args.entry_point_only:
                            if 'source_u'in failure:
                                values=refinements.setdefault(task,{}).setdefault(choice_key,[])
                                edge=failure.get('joint_edge')
                                if edge is not None and failure['source_u']in values:edge['source_progress_stalled']=True
                                if failure['source_u']not in values and not(edge is not None and edge['source_progress_stalled']):
                                    values.append(failure['source_u'])
                                    if failure['reason']!='search_budget_pending':new_refinement=failure['source_u']
                            if failure['reason']=='search_budget_pending':
                                # Keep every actual point-level state even when
                                # the dense budget stop has no source_u field.
                                failure['partial_point_follow']=dict(attempt['point_proposal'],
                                    refinement_reason=failure['reason'],dense_checked_samples=len(checks),
                                    dense_required_samples=len(samples))
                            elif 'trajectory_repair'not in attempt:
                                # A real dense witness still inserts its own
                                # source position into the next IK proposal.
                                failure['partial_point_follow']=dict(attempt['point_proposal'],q7=q.tolist(),source_u=u.tolist(),
                                    time_s=times.tolist(),entry_source_u=entry_u,geometry_checked_nodes_only=True,
                                    dense_verification_complete=False,refinement_reason=failure['reason'])
                            save()
                    event('candidate_result',task_id=task,robot_id=rid,tool=tool,status=attempt['status'],checked=len(checks),reason=None if failure is None else failure['reason'])
                    retry_edge=bool(args.entry_point_only and failure is not None
                        and(failure.get('joint_edge')or{}).get('source_progress_stalled')and failed_dense_edge_endpoint(attempt))
                    if ((new_refinement is not None or retry_edge)and perf_counter()<task_deadline
                            and fresh_queries-query_start<args.maximum_queries_per_task):
                        # A new exact-choice dense witness gets one immediate
                        # refinement attempt under the same original task budget.
                        choices.insert(choice_index+1,choice)
                        pending_retry_choice=choice;pending_retry_attempt=attempt
                        event('local_dense_refinement_retry_queued',task_id=task,robot_id=rid,tool=tool,
                            source_u=failure['source_u']if retry_edge else new_refinement,joint_edge_predecessor_retry=retry_edge,
                            source_attempt_index=len(record['attempts'])-1,
                            remaining_wall_s=max(0.,task_deadline-perf_counter()),
                            remaining_fresh_queries=max(0,args.maximum_queries_per_task-(fresh_queries-query_start)),
                            task_deadline_reset=False,fresh_query_counter_reset=False)
                    if failure is None:
                        # Use the already checked dense samples in final process-node order.
                        node_ids={row['segment']:row['observation_id']for row in process_sample_observations if row['alpha']==0.}
                        node_ids[len(q)-1]=next(row['observation_id']for row in process_sample_observations
                            if row['segment']==len(q)-2 and row['alpha']==1.)
                        mode=dict(mode_id='generated:'+route.candidate_id[:32],task_id=task,robot_id=rid,tool_symbol=tool,
                            process=dict(q7=q.tolist(),time_s=times.tolist(),source_u=u.tolist(),reference_revision=route.reference_revision),
                            current_numeric_pass=True,whole_process_reachable=True,body_self_verified=True,
                            static_component=dict(time_invariant_body_self_available=True,current_run_fresh=reused_queries==reuse_start,
                                observation_ids=checks,body_shifts_m=[0.,-.001,.001],thresholds_m=dict(body=.001,self=.001),
                                current_required_sampling_complete=True,
                                clearance_values_are_lower_bounds=True,
                                sampling=dict(maximum_time_step_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
                                    all_generated_command_nodes=True,checked_state_count=len(checks)),
                                required_current_sampling_gap_check=False,old_static_peers_inherited=False,joint_time_inherited=False),
                            maximum_original_error_m=maximum_error,maximum_fitted_error_m=max_fitted,
                            source_axis_reference_only=True,source_points_and_order_unchanged=True,
                            source_axis_reference_kind=prior_kind,
                            orientation_reference_kind=field.get('reference_kind','provided_orientation_field')if field else prior_kind,
                            orientation_field_followed=bool(field) and not args.entry_point_only,
                            point_only_redundant_follow=args.entry_point_only,
                            generation_metadata=dict(route.metadata,
                                point_search_probe_observation_ids=route.metadata.get('node_observation_ids',[]),
                                node_observation_ids=[node_ids[index]for index in range(len(q))]),
                            target_profile_id=packet['profile_id'],
                            initial_and_final_connections_verified=False,joint_verified=False,accepted=False)
                        if entry_choice:
                            mode.update(initial_corridor_anchor_id=anchor['anchor_id'],initial_corridor_entry_source_u=entry_u,
                                process_generated_from_reachable_entry=not independent_entry_search,
                                original_process_order_retained_after_reverse_ik=reverse_search,
                                initial_air_path_reference=dict(input=str(args.entry_corridor_input),anchor_id=anchor['anchor_id'],
                                    retained_static_sampling_complete=anchor['current_static_sampling_complete'])if not independent_entry_search else None,
                                generation_metadata=dict(mode['generation_metadata'],entry_anchor_id=anchor['anchor_id'],
                                    entry_anchor_tool_symbol=anchor['tool_symbol'],selected_outlet_tool_symbol=tool,
                                    entry_source_u_recomputed_for_selected_outlet=True,
                                    exact_anchor_retained=attempt.get('exact_initial_component_anchor_retained',False)))
                        if resolved_anchor and not independent_entry_search:
                            mode['initial_air_path_reference']=dict(anchor_reference,
                                retained_static_sampling_complete=anchor['current_static_sampling_complete'])
                        if mode['mode_id']in record['mode_ids']:continue
                        if args.entry_point_only and independent_entry_search:
                            mode.update(air_connections=[],connection_feedback=[],air_prefixes=[],
                                initial_component_connection_available=False,
                                new_entry_and_exit_to_initial_component_verified=False)
                        elif args.connect_known_corridors:
                            links=[];feedback=[]
                            if entry_follow is not None:
                                work=entry_follow['work_state'];endpoint_index=int(np.argmin(np.abs(u-entry_u)))
                                if not np.array_equal(q[endpoint_index],work['q7'][-1]):
                                    raise ValueError('Dense process entry differs from the verified gun-off entry endpoint')
                                entry_q=[list(row)for row in work['q7']];entry_t=list(work['time_s'])
                                for j in range(endpoint_index-1,-1,-1):
                                    entry_q.append(q[j].tolist());entry_t.append(entry_t[-1]+float(times[j+1]-times[j]))
                                ids=list(dict.fromkeys([i for path in entry_follow['qualified_edges']
                                    for i in path['static_component']['observation_ids']]+[
                                        row['observation_id']for row in process_sample_observations if row['segment']<endpoint_index]))
                                if not ids:
                                    ids=[observe(source,np.asarray(entry_q[0]))['observation_id']]
                                incoming=dict(air_path_id=mode['mode_id']+':continuous_entry_to_source_start',robot_id=rid,
                                    phase='approach',q7=entry_q,time_s=entry_t,tool_symbol=tool,
                                    tool_symbols=[tool]*len(entry_q),glue_on=[False]*len(entry_q),
                                    profile_id=packet['profile_id'],anchor_source=anchor_reference,
                                    closed_gun_rewind_from_source_u=entry_u,source_process_order_unchanged=True,
                                    body_self_verified=True,accepted=False,joint_verified=False,
                                    initial_prefix_current_sampling_verified=False,
                                    source_slices=[dict(source_result_file=str(out/'process_modes.json'),
                                        mode_id=mode['mode_id'],first_node=0,last_node=endpoint_index,reverse=True,
                                        process_curve_traversed_gun_off=True)],
                                    static_component=dict(observation_ids=ids,body_shifts_m=[0.,-.001,.001],
                                        thresholds_m=dict(body=.001,self=.001),current_required_sampling_complete=True,
                                        clearance_values_are_lower_bounds=True,sampling=dict(maximum_time_step_s=.025,
                                            maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
                                            all_generated_command_nodes=True,checked_state_count=len(ids))),
                                    nozzle_selection_events=([dict(time_s=0.,q7=entry_q[0],glue_on=False,
                                        from_tool=anchor['tool_symbol'],to_tool=tool)]if anchor['tool_symbol']!=tool else[]))
                                links.append(incoming);entry_air_paths[incoming['air_path_id']]=incoming
                            endpoints=([('retreat',q[-1],float(u[-1]))]if entry_follow is not None else
                                [('approach',q[0],float(u[0])),('retreat',q[-1],float(u[-1]))])
                            if entry_follow is None and entry_choice and reverse_search:endpoints.reverse()
                            if entry_follow is None and entry_choice and 0.<entry_u<1.:
                                endpoints.insert(0,('interior_connection',q[endpoint_index],float(u[endpoint_index])))
                            for phase,endpoint,endpoint_u in endpoints:
                                link,failed=connect_corridor(source,arm,mode['mode_id'],endpoint,phase,budget_available,source_u=endpoint_u)
                                if link and phase=='interior_connection':
                                    link.update(process_node_index=endpoint_index,source_u=float(u[endpoint_index]))
                                if link:links.append(link)
                                if failed:feedback.append(dict(phase=phase,**failed))
                                if entry_follow is None and entry_choice and link:break
                            if not links:
                                interior=list(dict.fromkeys(int(round((len(q)-1)*fraction))for fraction in (.5,.25,.75)))
                                for node_index in interior:
                                    if node_index in (0,len(q)-1):continue
                                    link,failed=connect_corridor(source,arm,mode['mode_id'],q[node_index],
                                        'interior_connection',budget_available,source_u=float(u[node_index]))
                                    if link:
                                        link.update(process_node_index=node_index,source_u=float(u[node_index]),
                                            air_path_id=mode['mode_id']+':interior:'+str(node_index))
                                        links.append(link);break
                                    if failed:
                                        for prefix in failed.get('retained_air_prefixes',[]):
                                            prefix.update(air_path_id=prefix['air_path_id']+':node:'+str(node_index),
                                                process_node_index=node_index,source_u=float(u[node_index]))
                                        feedback.append(dict(phase='interior_connection',
                                            process_node_index=node_index,source_u=float(u[node_index]),**failed))
                            mode.update(air_connections=links,connection_feedback=feedback,
                                air_prefixes=[path for item in feedback for path in item.get('retained_air_prefixes',[])],
                                initial_component_connection_available=bool(links),
                                new_entry_and_exit_to_initial_component_verified=
                                    {link['phase']for link in links}>={'approach','retreat'})
                            event('corridor_connections',task_id=task,mode_id=mode['mode_id'],passed=len(links),
                                failures=[f['reason']for f in feedback])
                        modes.append(mode);record['mode_ids'].append(mode['mode_id'])
                        record.update(status='body_self_process_passed',body_self_verified=True,mode_id=mode['mode_id'],robot_id=rid)
                        # A global body-clear proposal completes generation only; parent
                        # feedback connects it. Other requests still need native corridor evidence.
                        won=(sum(bool(m.get('initial_component_connection_available'))for m in modes if m['task_id']==task)
                            if args.connect_known_corridors and not(args.entry_point_only and independent_entry_search)
                            else len(record['mode_ids']))>=args.max_modes_per_task
                        if won:break
                finish_outlet_attempt()
                target_budget.update(actual_wall_s=perf_counter()-target_started,
                    actual_fresh_queries=fresh_queries-target_query_start)
                event('target_budget_finished',task_id=task,**target_budget)
                if fresh_queries-query_start>=args.maximum_queries_per_task:break
            if not record['mode_ids']:record['status']='no_mode_within_current_search'
            record.update(wall_s=perf_counter()-began,fresh_queries=fresh_queries-query_start,reused_source_states=reused_queries-reuse_start,
                body_self_passed_mode_count=len(record['mode_ids']),
                initial_component_connected_mode_count=sum(bool(m.get('initial_component_connection_available'))for m in modes if m['task_id']==task))
            save();event('task_finished',task_id=task,status=record['status'],wall_s=record['wall_s'])
        save();event('completed',full_process_passed=len(modes),tasks=len(records),fresh_queries=fresh_queries,reused_source_states=reused_queries)
    stream.close();events.close()
    return json.loads((out/'process_modes.json').read_text('utf-8'))


if __name__=='__main__':main()
