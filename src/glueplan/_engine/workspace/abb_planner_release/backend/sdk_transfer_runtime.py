"""Consider a reachable extra owner while keeping a verified parent intact."""
from time import perf_counter

from sdk_arm_transfer import insertions, probe
from sdk_exchange_search import _concurrency
from sdk_slack_overlap import _intervals
from sdk_transfer_assignment import compile_transfer
from sdk_transfer_static import transfer_receipt
from sdk_transfer_timing import transfer_hints
from sdk_exchange_runtime import draft_child, rank_exchange_hints, review_challenge
from shared_route_common_time import fingerprint


def rank_insertions(rows, chains, finishes):
    """Prefer unloading the critical chain without displacing later jobs."""
    def key(row):
        donor, receiver = row['from_robot'], row['to_robot']
        changed = dict(finishes)
        changed[donor] -= row['donor_motion_s']
        changed[receiver] += row['receiver_added_s']
        displaced = len(chains[receiver])-row['insert_index']
        return (max(changed.values()), displaced, row['receiver_added_s'],
                row['mode_id'], row['insert_index'])
    return sorted(rows, key=key)


def try_transfer(station, parent, master, modes, current_modes, components, execution,
                 static, library, folder, geometry, progress, *, deadline_s):
    from paper_air_feedback import _physical_tool_groups
    from paper_cold_modes import user_provider
    from paper_cooperative_runtime import execution_components, save
    from schedule_current_execution import CurrentPairGeometry
    from temporal_reservation_policy import make_temporal_proposal_ranker
    chains = components['robot_chains']
    if len(chains) < 2 or not all(chains.values()) or parent['unresolved_task_ids']:
        return None
    owners = {op['task_id']: r for r, seq in chains.items() for op in seq}
    clock = execution['common_clock']
    finishes = {e['robot_id']:e['time_s'] for e in clock['original_events']
                if e['event_code']=='EXECUTION_END'}
    alternatives = {m['mode_id']: m for m in current_modes
                    if m['task_id'] in owners and owners[m['task_id']] != m['robot_id']
                    and finishes[owners[m['task_id']]] >= clock['Cmax_s']-1e-7}
    if not alternatives or perf_counter() >= deadline_s:
        return None
    started = perf_counter()
    extra = user_provider(station).get('paths', [])
    groups, rows = {}, []
    for mode in alternatives.values():
        rid = mode['robot_id']
        if rid not in groups:
            groups[rid] = _physical_tool_groups(station, geometry, rid)
        if mode['tool_symbol'] not in groups[rid]:
            continue
        rows.extend(insertions(components, execution, mode, extra, physical_groups=groups[rid]))
    if not rows:
        return None
    ranked_rows = rank_insertions(rows, chains, finishes)
    root = folder/'cycle_optimization'
    signature = fingerprint([clock['clock_sha256'], ranked_rows])
    previous = parent.get('transfer_search', {})
    offset = previous.get('tried',0) if previous.get('search_key')==signature else 0
    if offset >= len(ranked_rows):
        return None
    row = ranked_rows[offset]
    attempt = root/('transfer_'+signature[:16]+'_'+str(offset))
    attempt.mkdir(parents=True, exist_ok=True)
    mode = alternatives[row['mode_id']]
    detail = {k:row[k] for k in ('task_id','mode_id','from_robot','to_robot','insert_index',
                                 'remove_index','receiver_added_s','donor_motion_s')}
    trace = dict(source_clock_sha256=clock['clock_sha256'], candidates=len(rows),
                 selected=detail.copy(), index=offset, search_key=signature)
    def record(status, *, consumed=True):
        parent['transfer_search'] = dict(search_key=signature, tried=offset+int(consumed),
                                         candidates=len(rows), latest=status)
        trace['status'] = status
        save(attempt/'task_exchange.json', trace)
        save(folder/'result.json', parent)
    progress(dict(stage='arm_transfer', message=f"换臂候选 {len(rows)} 组，检查 {row['task_id']} "
                  f"{row['from_robot']} → {row['to_robot']}"))
    trial = probe(components, mode, extra, groups[row['to_robot']], row)
    new_master, assignments, paths = compile_transfer(components,master,trial,mode,parent['constraint'])
    child = draft_child(parent,new_master,assignments,'reachable_arm_transfer')
    child['arm_transfer'] = detail
    chosen = {r['mode_id'] for r in assignments}
    selected = [m for m in modes if m['mode_id'] in chosen and m['mode_id'] != mode['mode_id']] + [mode]
    proposed = execution_components(child,new_master,selected,paths)
    source = dict(components,physical_components=parent.get('physical_components'))
    checked = transfer_receipt(station,source,proposed,static,mode,extra)
    if not checked:
        record('insufficient_static_evidence')
        return None
    trace.update(static_reuse=checked['reuse'], child_assignment_id=child['assignment_id'])
    _, spans, _ = _intervals(execution)
    baseline = _concurrency(spans,{})
    profile = station.scenario.profile
    oracle = CurrentPairGeometry(geometry,profile)
    options, stats = transfer_hints(proposed,profile,row,execution['start_delays_s'],oracle,
                        bound=clock['Cmax_s'],minimum=baseline[len(chains)],deadline_s=deadline_s)
    trace.update(stats=stats, proposals=options)
    # A positive common window is required by this particular neural ranker.
    options = [p for p in options if p['processing_windows_s']]
    if not options or perf_counter() >= deadline_s:
        timed_out = stats['timeout'] or perf_counter() >= deadline_s
        record('budget' if timed_out else 'no_timing_hint', consumed=not timed_out)
        return None
    ranker = make_temporal_proposal_ranker(profile,oracle,station=station)
    ranked = rank_exchange_hints(proposed,profile,options,ranker,clock['clock_sha256'],clock['Cmax_s'])
    proposed.update(start_delay_hints_s=[p['start_delays_s'] for p in ranked],
                    start_air_node_wait_hints_s=[p['air_node_waits_s'] for p in ranked],
                    start_delay_hint_sources=[p['source'] for p in ranked])
    trace.update(neural_order=ranked,search_time_s=perf_counter()-started)
    record('pending_clock',consumed=False)
    last = perf_counter()
    def observe(event):
        nonlocal last
        if len(oracle.results)>25000:
            oracle.results.clear()
        if perf_counter()-last > 5.:
            last = perf_counter()
            progress(dict(stage='arm_transfer_clock',new_pair_queries=oracle.queries,
                          phase=event['checking_phase'],time_s=event['time_s'],
                          message=f"换臂机间核验，原生查询 {oracle.queries} 次"))
    accepted = review_challenge(station,parent,child,proposed,checked,new_master,selected,paths,
                       library,oracle,ranker,attempt,progress,observe,deadline_s,clock,baseline,
                       trace,ranked,started,scope='reachable_arm_transfer_and_prefix_release')
    if accepted is None:
        record('not_adopted', consumed=perf_counter()<deadline_s)
    else:
        trace['successor_run_id'] = accepted['run_id']
        record('accepted')
    return accepted

