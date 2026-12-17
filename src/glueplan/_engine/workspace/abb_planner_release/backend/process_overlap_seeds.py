"""Find useful concurrent processing intervals on the registered processing-arm roster.

Local geometry results provide timing seeds, never a complete-plan admission.
Task membership follows registered rail regions and vehicle sides. All poses,
tools, motion durations and dispensing events come from the selected commands.
"""
from bisect import bisect_right
from itertools import product
from math import ceil
from time import perf_counter

from compose_current_execution import compose_execution
from schedule_current_execution import check_pairs
from shared_route_common_time import fingerprint


class OverlapBudgetReached(RuntimeError):
    pass


def rail_region_groups(profile, robots):
    data = profile.to_dict()
    regions, description = {}, {}
    for robot in robots:
        item = data['robots'][robot]
        low, high = item['center_world_X_bounds_m']
        rail = data['rails'][item['shared_rail_id']]
        region = item['rail_region']
        if not isinstance(region, str) or not region or rail['world_X_interval_m'] != [low, high]:
            raise ValueError('Actual rail domain and registered region disagree: '+robot)
        side = item['vehicle_side']
        if side not in ('left', 'right'):
            raise ValueError('A registered vehicle side is required: '+robot)
        regions.setdefault(region, []).append(robot)
        description[robot] = dict(region=region, vehicle_side=side,
            center_world_X_bounds_m=[low, high], rail_id=item['shared_rail_id'])
    return {region: tuple(sorted(members)) for region, members in sorted(regions.items())}, description


class OriginalTimeline:
    """Interpolate original command segments, including actual adjacent air moves."""
    def __init__(self, events, robots):
        self.nodes = {r: sorted((e for e in events if e['robot_id'] == r),
                               key=lambda e: (e['time_s'], e['sequence'])) for r in robots}
        self.times = {r: [e['time_s'] for e in self.nodes[r]] for r in robots}
        self.completion = {r: self.times[r][-1] for r in robots}

    def state(self, robot, global_time, delays):
        t = global_time-delays.get(robot, 0.)
        nodes, times = self.nodes[robot], self.times[robot]
        i = max(0, bisect_right(times, t)-1)
        a = nodes[i]
        q = a['q7']
        if 0. <= t < times[-1] and t != times[i]:
            b = nodes[i+1]
            fraction = (t-times[i])/(times[i+1]-times[i])
            q = [x+fraction*(y-x) for x, y in zip(q, b['q7'])]
        out = {k: a.get(k) for k in ('tool_symbol', 'glue_on', 'owner_id', 'phase',
                                    'seam_id', 'operation_index')}
        out['q7'] = list(q)
        if t < 0. or t >= times[-1]:
            out.update(glue_on=False, phase='hold')
        return out

    def interval_clock(self, robots, delays, start, end, *, coarse=False):
        """Keep every source boundary and bound time plus seven-axis increments."""
        if end <= start:
            raise ValueError('Positive local interval required')
        period, joint_step, rail_step = (.1, .04, .016) if coarse else (.025, .01, .004)
        boundaries = {start, end}
        for robot in robots:
            delay = delays.get(robot, 0.)
            boundaries.update(t+delay for t in self.times[robot] if start < t+delay < end)
        boundaries = sorted(boundaries)
        sample_times = [start]
        for ta, tb in zip(boundaries, boundaries[1:]):
            count = max(1, ceil((tb-ta)/period))
            for robot in robots:
                qa = self.state(robot, ta, delays)['q7']
                qb = self.state(robot, tb, delays)['q7']
                count = max(count, ceil(abs(qa[0]-qb[0])/rail_step),
                            *(ceil(abs(x-y)/joint_step) for x, y in zip(qa[1:], qb[1:])))
            sample_times.extend(ta+(tb-ta)*i/count for i in range(1, count))
            sample_times.append(tb)
        return dict(rows=[dict(time_s=t, robots={r: self.state(r, t, delays) for r in robots})
                          for t in sample_times], interval_s=[start, end],
                    all_original_boundaries_included=True, maximum_period_s=period,
                    maximum_joint_step_rad=joint_step, maximum_rail_step_m=rail_step)


def trace_pair_barriers(clear, active_a, active_b):
    """Trace local repair targets on a sampled pair of ordered motion chains.

    Each axis labels strictly interior dispensing samples with an operation key
    and other samples with None. A monotone walk may hold either arm even during
    processing. It is an optimistic diagnostic, never a verified trajectory.
    """
    m, n = len(active_a), len(active_b)
    if not m or not n or len(clear) != m or any(len(row) != n for row in clear):
        raise ValueError('A nonempty rectangular grid matching both operation axes is required')

    def traverse(step):
        costs, parents = {}, {}
        def ordered(size):
            return range(size) if step == 1 else range(size-1, -1, -1)
        for i in ordered(m):
            for j in ordered(n):
                prev = [(i-step, j-step), (i-step, j), (i, j-step)]
                parent = min((p for p in prev if p in costs), key=costs.get, default=None)
                blocks, length = costs[parent] if parent is not None else (0, 0)
                costs[i, j] = (blocks + int(not clear[i][j]), length+1)
                parents[i, j] = parent
        return costs, parents

    forward, pred = traverse(1)
    backward, succ = traverse(-1)
    def blocked_path(cell, links):
        cells = []
        while cell is not None:
            i, j = cell
            if not clear[i][j]:
                cells.append([i, j])
            cell = links[cell]
        return cells

    candidates = {}
    for i, a in enumerate(active_a):
        if a is None:
            continue
        for j, b in enumerate(active_b):
            if b is None:
                continue
            info = candidates.setdefault((a, b), dict(operations=[a, b], sampled=0,
                clear=0, connected=0, best=None))
            info['sampled'] += 1
            if not clear[i][j]:
                continue
            info['clear'] += 1
            f, lf = forward[i, j]
            r, lr = backward[i, j]
            info['connected'] += int(f+r == 0)
            choice = (f+r, max(f, r), lf+lr, i, j)
            if info['best'] is None or choice < info['best']:
                info['best'] = choice
    for info in candidates.values():
        choice = info.pop('best')
        if choice is None:
            info.update(action='search_process_pose')
            continue
        count, _, _, i, j = choice
        before = blocked_path((i, j), pred)[::-1]
        after = blocked_path((i, j), succ)
        info.update(anchor=[i,j], blocked_samples=count, prefix_blockers=before,
                    suffix_blockers=after, action='repair_motion' if count else 'test_timing')
    return dict(pairs=list(candidates.values()), scope='local_sampled_diagnostic',
                joint_verified=False, excludes_whole_task=False)


def _quantized_delays(tasks, desired_starts):
    anchor = max(t['process_start_s']-desired_starts[r] for r, t in tasks.items())
    # Same 25 ms ticks as the full-chain scheduler: verify the actual seed, not
    # a nearby unrounded alignment which the scheduler would silently change.
    return {r: round(max(0, round((anchor+desired_starts[r]-t['process_start_s'])/.025))*.025, 9)
            for r, t in tasks.items()}


def _proposal(tasks, delays, timeline, **metadata):
    starts = {r: t['process_start_s']+delays[r] for r, t in tasks.items()}
    ends = {r: starts[r]+t['duration_s'] for r, t in tasks.items()}
    overlap = [max(starts.values()), min(ends.values())]
    out = dict(tasks=tasks, start_delays_s=delays, process_starts_s=starts,
               process_ends_s=ends, overlap_interval_s=overlap,
               overlap_duration_s=max(0., overlap[1]-overlap[0]),
               estimated_full_chain_Cmax_s=max(timeline.completion[r]+delays.get(r, 0.)
                                               for r in timeline.completion), **metadata)
    out['proposal_id'] = fingerprint(dict(modes={r:t['mode_id'] for r,t in tasks.items()},
                                          delays=delays))
    return out


def _rank(proposal):
    return (-len(proposal['tasks']), proposal['estimated_full_chain_Cmax_s'],
            -proposal['overlap_duration_s'],
            sum(proposal['start_delays_s'].values()), proposal['proposal_id'])


def _aligned_proposals(groups, timeline, maximum, **metadata):
    """One bounded merge rule for any number of registered processing groups."""
    if not groups or any(not group for group in groups):
        return []
    retained = _distinct_modes_first(groups[0])[:maximum]
    for group in groups[1:]:
        candidates = {}
        for left, right in product(retained, group):
            if set(left['tasks']) & set(right['tasks']):
                raise ValueError('Processing groups must have distinct robot members')
            tasks = dict(left['tasks'], **right['tasks'])
            left_length, right_length = left['overlap_duration_s'], right['overlap_duration_s']
            for alignment, delta in (('start', 0.), ('center', (left_length-right_length)/2),
                                     ('end', left_length-right_length)):
                desired = {r:s-left['overlap_interval_s'][0] for r,s in left['process_starts_s'].items()}
                desired.update({r:s-right['overlap_interval_s'][0]+delta
                                for r,s in right['process_starts_s'].items()})
                proposal = _proposal(tasks, _quantized_delays(tasks, desired), timeline,
                    alignment=alignment, source_proposal_ids=[left['proposal_id'], right['proposal_id']], **metadata)
                if proposal['overlap_duration_s'] > 0.:
                    candidates.setdefault(proposal['proposal_id'], proposal)
        retained = _distinct_modes_first(candidates.values())[:maximum]
    return retained


def _regional_proposals(region, robots, tasks_by_robot, timeline, maximum):
    groups = [[_proposal({r:task}, {r:0.}, timeline, region=region, alignment='source')
               for task in tasks_by_robot[r]] for r in robots]
    return _aligned_proposals(groups, timeline, maximum, region=region)


def _distinct_modes_first(proposals):
    ordered = sorted(proposals, key=_rank)
    # Timing variants of one task combination must not consume the physical
    # query budget before other actual processing combinations are tried.
    representatives, remaining, mode_sets = [], [], set()
    for proposal in ordered:
        modes = tuple(proposal['tasks'][r]['mode_id'] for r in sorted(proposal['tasks']))
        if modes in mode_sets:
            remaining.append(proposal)
        else:
            representatives.append(proposal)
            mode_sets.add(modes)
    return representatives + remaining


def _joint_proposals(accepted_groups, timeline, maximum):
    return _aligned_proposals([accepted_groups[region] for region in sorted(accepted_groups)],
                              timeline, maximum)


def find_process_overlap_seeds(components, bridges, profile, oracle, *,
        pair_candidates_per_region=48, retained_pairs_per_region=12,
        joint_candidates=48, maximum_hints=6, wall_seconds=900.,
        maximum_fresh_queries=150000, on_record=None, on_candidate=None):
    """Actual space compatibility guides timing; full-chain approval stays separate."""
    started = perf_counter()
    fresh_at_start, reused_at_start = oracle.queries, oracle.reused
    robots = tuple(sorted(profile.robot_ids))
    if set(components['robot_chains']) != set(robots):
        raise ValueError('Execution chains must match the complete registered robot roster')
    base = compose_execution(components, bridges, profile, screening_only=True)
    if base.get('common_clock') is None:
        return dict(status='missing_complete_chain', source_result=base,
                    start_delay_hints_s=[], start_delay_hint_sources=[], accepted=False, joint_verified=False)
    events = base['common_clock']['original_events']
    timeline = OriginalTimeline(events, robots)
    command_digest = base['common_clock']['command_clock_sha256']
    del base
    starts = {(e['robot_id'],e['seam_id']): e['time_s'] for e in events
              if e['event_code'] == 'DISPENSE_START'}
    tasks_by_robot = {r: [dict(robot_id=r, task_id=o['task_id'], mode_id=o['mode_id'],
                              tool_symbol=o['tool_symbol'], order=o['order'],
                              process_start_s=starts[(r,o['task_id'])],
                              duration_s=o['process']['time_s'][-1]-o['process']['time_s'][0])
                          for o in operations if o['process']['time_s'][-1] > o['process']['time_s'][0]]
                      for r,operations in components['robot_chains'].items()}
    active_robots = tuple(r for r in robots if tasks_by_robot[r])
    if len(active_robots) < 2:
        return dict(status='insufficient_active_processing_robots', robot_ids=list(active_robots),
            execution_robot_ids=list(robots), start_delay_hints_s=[], start_delay_hint_sources=[],
            selected_processing_overlap_candidates=[], mode_pair_failure_feedback=[],
            local_only=True, accepted=False, joint_verified=False, requires_full_chain_verification=True)
    groups, grouping = rail_region_groups(profile, active_robots)
    accepted_groups = {region: [] for region in groups}
    trials, accepted_joint, failures = [], [], []
    exhausted = None

    def budgeted_oracle(a, state_a, b, state_b):
        if perf_counter()-started >= wall_seconds:
            raise OverlapBudgetReached('wall_seconds')
        if oracle.queries-fresh_at_start >= maximum_fresh_queries:
            raise OverlapBudgetReached('maximum_fresh_queries')
        return oracle(a, state_a, b, state_b)

    def evaluate(proposal, stage):
        nonlocal exhausted
        index = len(trials)
        selected_robots = tuple(sorted(proposal['tasks']))
        # For a regional group compare all complete selected processing
        # segments. Outside their overlap the other arm follows its actual
        # preceding/following command, rather than an invented held endpoint.
        interval = ([min(proposal['process_starts_s'].values()), max(proposal['process_ends_s'].values())]
                    if stage == 'regional_processing' else proposal['overlap_interval_s'])
        trial = dict(proposal, candidate_index=index, stage=stage, checked_interval_s=interval,
                     local_processing_compatibility_verified=False,
                     full_chain_accepted=False, requires_full_chain_verification=True)
        checked = 0
        def record(row):
            nonlocal checked
            checked += 1
            if on_record is not None:
                on_record(dict(row, candidate_index=index, stage=stage,
                               selected_mode_ids={r:t['mode_id'] for r,t in proposal['tasks'].items()}))
        try:
            coarse = timeline.interval_clock(selected_robots, proposal['start_delays_s'], *interval, coarse=True)
            screen = check_pairs(coarse, budgeted_oracle, on_record=record)
            screen['acceptance_grid'] = False
            trial['screen_result'] = screen
            if screen['status'] == 'sampled_pair_clear':
                dense = timeline.interval_clock(selected_robots, proposal['start_delays_s'], *interval)
                result = check_pairs(dense, budgeted_oracle, on_record=record)
                trial['local_sample_count'] = len(dense['rows'])
                trial['expected_pair_checks'] = len(dense['rows'])*len(selected_robots)*(len(selected_robots)-1)//2
                trial['local_sampling'] = {k:v for k,v in dense.items() if k not in ('rows', 'interval_s')}
                trial['local_processing_compatibility_verified'] = (
                    result['status']=='sampled_pair_clear' and result['all_pairs_checked'] and
                    result['checked_pairs']==trial['expected_pair_checks'])
            else:
                result = screen
            trial['pair_result'] = result
        except OverlapBudgetReached as exc:
            exhausted = str(exc)
            trial['pair_result'] = dict(status='budget_unresolved', reason=exhausted,
                                       all_pairs_checked=False, checked_pairs=checked)
        witness = trial['pair_result'].get('witness')
        if witness is not None:
            failures.append(dict(candidate_index=index, proposal_id=proposal['proposal_id'], stage=stage,
                selected_tasks=proposal['tasks'], start_delays_s=proposal['start_delays_s'],
                observed_pair=[witness['robot_a'],witness['robot_b']],
                observed_owner_ids=[witness['state_a']['owner_id'],witness['state_b']['owner_id']],
                observed_task_ids=[witness['state_a'].get('seam_id'),witness['state_b'].get('seam_id')],
                observed_phases=[witness['state_a']['phase'],witness['state_b']['phase']],
                witness=witness, feedback_scope='this_pair_mode_alignment_only',
                excludes_whole_task=False))
        trials.append(trial)
        if on_candidate is not None:
            on_candidate(trial)
        return trial

    regional_proposals = {region:_regional_proposals(region, members, tasks_by_robot, timeline,
                                                    pair_candidates_per_region)
                          for region,members in groups.items()}
    joint_seen = set()

    def explore_joint(maximum_new):
        # A complete-roster combination can be tested as soon as each region
        # has one checked choice. Filling every regional beam first can consume
        # the entire physical-query budget without ever testing cooperation.
        if exhausted or len(joint_seen) >= joint_candidates or any(not v for v in accepted_groups.values()):
            return
        examined = 0
        for proposal in _joint_proposals(accepted_groups, timeline, joint_candidates):
            if proposal['proposal_id'] in joint_seen:
                continue
            joint_seen.add(proposal['proposal_id'])
            trial = evaluate(proposal, 'joint_processing_overlap')
            if trial['local_processing_compatibility_verified']:
                accepted_joint.append(trial)
            examined += 1
            if exhausted or examined >= maximum_new or len(joint_seen) >= joint_candidates:
                break

    # Alternate regional expansion with full-roster checks under the same
    # query/wall budget; no regional or local result admits a full execution.
    for index in range(pair_candidates_per_region):
        for region in groups:
            if len(accepted_groups[region]) >= retained_pairs_per_region or index >= len(regional_proposals[region]):
                continue
            trial = evaluate(regional_proposals[region][index], 'regional_processing')
            if trial['local_processing_compatibility_verified']:
                accepted_groups[region].append(trial)
            if exhausted:
                break
        if not exhausted:
            explore_joint(1)
        if exhausted or all(len(v)>=retained_pairs_per_region for v in accepted_groups.values()):
            break
    if not exhausted:
        explore_joint(joint_candidates-len(joint_seen))
    # Keep both long simultaneous processing and a small full-chain completion
    # bound. Neither objective is inferred from task count or ID symmetry.
    ordered = sorted(accepted_joint, key=_rank)
    fastest = sorted(accepted_joint, key=lambda p:(p['estimated_full_chain_Cmax_s'], -p['overlap_duration_s']))
    selected, seen_delays, seen_mode_sets = [], set(), set()
    # Cover different actual task combinations before keeping several timing
    # variants of one long combination. Those variants share the same early
    # route conflicts and otherwise crowd out useful allocation alternatives.
    for require_new_modes in (True,False):
        for i in range(max(len(ordered),len(fastest))):
            for pool in (ordered,fastest):
                if i >= len(pool) or len(selected) >= maximum_hints:
                    continue
                proposal = pool[i]
                signature = tuple(proposal['start_delays_s'].get(r,0.) for r in robots)
                modes = tuple(proposal['tasks'][r]['mode_id'] for r in active_robots)
                if signature in seen_delays or require_new_modes and modes in seen_mode_sets:
                    continue
                selected.append(proposal)
                seen_delays.add(signature);seen_mode_sets.add(modes)
    return dict(schema='processing_overlap_start_delay_seeds/v1',
        status='local_overlap_seeds_found' if selected else 'local_overlap_not_found_in_budget',
        run_id=components['run_id'], profile_id=profile.profile_id,
        source_command_clock_sha256=command_digest, robot_region_groups=grouping,
        robot_ids=list(active_robots), execution_robot_ids=list(robots),
        region_robot_groups={region:list(members) for region,members in groups.items()},
        selected_processing_overlap_candidates=selected,
        start_delay_hints_s=[{r:p['start_delays_s'].get(r,0.) for r in robots} for p in selected],
        start_delay_hint_sources=[dict(type='actual_processing_overlap',
            proposal_id=p['proposal_id'], candidate_index=p['candidate_index'],
            selected_tasks=p['tasks'], overlap_interval_s=p['overlap_interval_s'],
            overlap_duration_s=p['overlap_duration_s'],
            estimated_full_chain_Cmax_s=p['estimated_full_chain_Cmax_s'],
            robot_ids=list(active_robots), execution_robot_ids=list(robots),
            local_pair_result=p['pair_result'], not_verified_for_this_run=True,
            full_chain_accepted=False, requires_full_chain_verification=True) for p in selected],
        regional_candidates_checked={region:sum(t['stage']=='regional_processing' and t.get('region')==region for t in trials) for region in groups},
        regional_candidates_passed={region:len(v) for region,v in accepted_groups.items()},
        joint_candidates_checked=sum(t['stage']=='joint_processing_overlap' for t in trials),
        joint_candidates_passed=len(accepted_joint), trials=trials,
        candidate_service_policy='regional_expansion_interleaved_with_complete_processing_roster',
        mode_pair_failure_feedback=failures,
        geometry_queries=oracle.queries-fresh_at_start, reused_pair_queries=oracle.reused-reused_at_start,
        wall_s=perf_counter()-started, exhausted_budget=exhausted,
        budget=dict(pair_candidates_per_region=pair_candidates_per_region,
                    retained_pairs_per_region=retained_pairs_per_region,
                    joint_candidates=joint_candidates, maximum_hints=maximum_hints,
                    wall_seconds=wall_seconds, maximum_fresh_queries=maximum_fresh_queries),
        source_task_order_preserved=True, source_motion_duration_preserved=True,
        local_only=True, accepted=False, joint_verified=False,
        full_chain_accepted=False, physical_execution_authorized=False)
