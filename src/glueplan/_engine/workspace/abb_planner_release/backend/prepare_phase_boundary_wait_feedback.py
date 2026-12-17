"""Use an actual timing counterexample to propose earlier gun-off holds.

The source common-processing interval is kept intact. Only existing original
air-path boundary nodes are used, with a finite set of numerically proposed
holds. An anchor skipped after prior attempts is not declared infeasible.
All candidate timings require the ordinary full-roster geometry check.
"""
from copy import deepcopy
from math import ceil
from pathlib import Path
import argparse
import json

from compose_current_execution import compose_execution
from shared_rail_station_profile import SharedRailStationProfile


def processing_intervals(events, processing_robot_ids):
    if isinstance(processing_robot_ids,(str,bytes)):raise ValueError('Explicit processing robot identities required')
    identities=tuple(processing_robot_ids)
    if not identities or any(not isinstance(r,str)or not r for r in identities)or len(set(identities))!=len(identities):
        raise ValueError('A nonempty unique processing robot set is required')
    robots=set(identities);active, last, windows = set(), 0., []
    for e in sorted((e for e in events if e['event_code'] in ('DISPENSE_START', 'DISPENSE_END') and e['robot_id'] in robots),
                    key=lambda e: (e['time_s'], e['sequence'])):
        at = e['time_s']
        if active == robots and at > last:
            if windows and abs(windows[-1][1]-last) < 1e-9:
                windows[-1][1] = at
            else:
                windows.append([last, at])
        (active.add if e['event_code'] == 'DISPENSE_START' else active.discard)(e['robot_id'])
        last = at
    return windows


def prepare(components, profile_data, trial, search_result, *, limit=8, minimum_overlap_s=1.,
            current_clock=None):
    if search_result['run_id'] != components['run_id'] or search_result['profile_id'] != components['profile_id']:
        raise ValueError('Actual search does not bind this full component input')
    if profile_data['profile_id']!=components['profile_id']:
        raise ValueError('Station profile does not bind this component input')
    if trial['pair_result']['status'] != 'conflict':
        raise ValueError('Phase-boundary feedback requires an actual collision counterexample')
    if not any(t['candidate_index'] == trial['candidate_index'] and
               t['clock_sha256'] == trial['clock_sha256'] for t in search_result['trials']):
        raise ValueError('Counterexample is not present in the actual search evidence')
    if current_clock is None:
        payload = deepcopy(profile_data); profile_id = payload.pop('profile_id')
        profile = object.__new__(SharedRailStationProfile)
        object.__setattr__(profile, '_payload', json.dumps(payload, ensure_ascii=True, separators=(',', ':')).encode('ascii'))
        object.__setattr__(profile, 'profile_id', profile_id)
        execution = compose_execution(components, [], profile,
            start_delays_s=trial['start_delays_s'], air_node_waits_s=trial['air_node_waits_s'], screening_only=True)
        clock = execution['common_clock']
    else:
        clock = current_clock
    if clock['clock_sha256'] != trial['clock_sha256']:
        raise ValueError('Counterexample clock cannot be reproduced exactly')
    events = clock['original_events']; witness = trial['pair_result']['witness']
    processing_robots=[r for r,chain in components['robot_chains'].items()if chain]
    windows = [w for w in processing_intervals(events,processing_robots) if w[1]-w[0] >= minimum_overlap_s-1e-9]
    if minimum_overlap_s<=0:
        # Ordinary Cmax coordination must not be blocked by an overlap window
        # which lies after this actual first conflict and has never executed.
        windows=[w for w in windows if w[1]<=witness['time_s']+1e-9]
    if not windows and minimum_overlap_s>0:
        raise ValueError('No existing common-processing interval satisfies the requested constraint')
    preserved = (windows[0] if minimum_overlap_s>0 else windows[-1]) if windows else None
    earliest_boundary_s = preserved[1] if preserved else 0.
    tried = {(r['robot_id'], r['air_owner_id'], r['air_source_node_index'])
             for r in search_result.get('proposed_hold_conflicts', [])}
    for t in search_result['trials']:
        r = t.get('repair_source') or {}
        if all(k in r for k in ('robot_id', 'air_owner_id', 'air_source_node_index')):
            tried.add((r['robot_id'], r['air_owner_id'], r['air_source_node_index']))
    original_nodes={(e['robot_id'],e['air_owner_id'],e['air_source_node_index']):e for e in events
        if e['event_code']=='PATH_SAMPLE' and 'air_source_node_index'in e}
    pose_key=lambda e:(e['robot_id'],tuple(e['q7']),e['tool_symbol'])
    tried_poses={pose_key(original_nodes[key]) for key in tried if key in original_nodes}
    finishes={e['robot_id']:e['time_s'] for e in events if e['event_code']=='EXECUTION_END'}
    proposals, seen, contexts = [], set(), {}
    for side, peer_side in (('a', 'b'), ('b', 'a')):
        robot, peer = witness['robot_'+side], witness['robot_'+peer_side]
        peer_owner = witness['state_'+peer_side]['owner_id']
        release = max(e['time_s'] for e in events if e['robot_id'] == peer and e['owner_id'] == peer_owner)
        own = [e for e in events if e['robot_id'] == robot]
        max_indices = {}
        for e in own:
            if e['event_code'] == 'PATH_SAMPLE' and 'air_source_node_index' in e:
                owner = e['air_owner_id']
                max_indices[owner] = max(e['air_source_node_index'], max_indices.get(owner, -1))
        initial_q=profile_data['robots'][robot]['initial_q7']
        def available_after_existing_wait(e):
            if e['event_code']=='WAIT_END':return e['time_s']
            return e['time_s']+trial['air_node_waits_s'].get(robot,{}).get(
                e['air_owner_id'],{}).get(str(e['air_source_node_index']),0.)
        candidates=[e for e in own if e['event_code']in ('PATH_SAMPLE','WAIT_END') and
                    'air_source_node_index'in e and not e['glue_on']]
        last_exterior=max((available_after_existing_wait(e)for e in candidates
            if e['q7']==initial_q and available_after_existing_wait(e)<=witness['time_s']+1e-9),
            default=0.)
        context=max(earliest_boundary_s,last_exterior);contexts[robot]=context
        nodes=sorted((e for e in candidates if context-1e-9<=available_after_existing_wait(e)
                      <witness['time_s']-1e-9),key=lambda e:(available_after_existing_wait(e),
                          e['event_code']!='WAIT_END',e['sequence']))
        for node in nodes:
            owner, index = node['air_owner_id'], node['air_source_node_index']
            if (index not in (0,max_indices[owner]) and node['event_code']!='WAIT_END'
                    and node['q7']!=initial_q):
                continue
            if (robot,owner,index)in tried or pose_key(node)in tried_poses:
                continue
            identity = pose_key(node)
            if identity in seen:
                continue
            seen.add(identity)
            # Clear the complete actual interfering peer phase, not only the
            # first colliding sample. A finite 25 ms grid remains a proposal.
            available=available_after_existing_wait(node)
            duration = ceil((release-available+.025-1e-10)/.025)*.025
            if duration <= 0:
                continue
            waits = deepcopy(trial['air_node_waits_s'])
            block = waits.setdefault(robot, {}).setdefault(owner, {})
            block[str(index)] = block.get(str(index), 0.)+round(duration, 9)
            proposal = dict(robot_id=robot, peer_robot_id=peer, air_owner_id=owner,
                air_source_node_index=index, original_boundary_time_s=node['time_s'],
                available_after_existing_wait_s=available,boundary_event_code=node['event_code'],
                boundary_q7=node['q7'],boundary_tool_symbol=node['tool_symbol'],
                after_latest_registered_initial_pass_s=context,
                physically_different_from_previously_tried_holds=True,
                added_wait_s=round(duration, 9), peer_phase_release_s=release,
                estimated_Cmax_s=max(clock['Cmax_s'],finishes[robot]+duration),
                source_counterexample_time_s=witness['time_s'], preserved_processing_interval_s=preserved,
                start_delays_s=deepcopy(trial['start_delays_s']), air_node_waits_s=waits,
                rule='backtrack_to_untried_original_phase_boundary',
                geometry_verified=False, inherited_acceptance=False)
            proposals.append(proposal)
    # Early phase boundaries deliberately broaden the search after the near
    # nodes were actually rejected. No task/robot/time is hard-coded here.
    proposals.sort(key=lambda p: (p['estimated_Cmax_s'],p['original_boundary_time_s'],
                                 p['robot_id'],p['added_wait_s']))
    alternatives={}
    for proposal in proposals:alternatives.setdefault(proposal['robot_id'],proposal)
    selected=sorted(alternatives.values(),key=lambda p:(p['estimated_Cmax_s'],p['original_boundary_time_s']))[:limit]
    selected_ids={id(p)for p in selected}
    selected.extend(p for p in proposals if id(p)not in selected_ids)
    proposals=sorted(selected[:limit],key=lambda p:(p['estimated_Cmax_s'],p['original_boundary_time_s'],p['robot_id']))
    variant = deepcopy(components)
    origins=components.get('start_delay_hint_sources',[])
    source_repair=trial.get('repair_source')or{}
    hint_index=source_repair.get('start_delay_hint_index')
    root_index=source_repair.get('root_candidate_index')
    if hint_index is None and root_index is not None:
        root=next((t for t in search_result['trials']if t['candidate_index']==root_index),{})
        hint_index=(root.get('repair_source')or{}).get('start_delay_hint_index')
    origin=(origins[hint_index] if hint_index is not None and 0<=hint_index<len(origins)
            else origins[0] if origins else dict(type='phase_boundary_wait_feedback'))
    variant['start_delay_hints_s'] = [p['start_delays_s'] for p in proposals]
    variant['start_air_node_wait_hints_s'] = [p['air_node_waits_s'] for p in proposals]
    variant['start_delay_hint_sources'] = [dict(origin, phase_boundary_feedback=p,
        numerical_timing_only=True, inherited_acceptance=False, full_chain_accepted=False,
        not_verified_for_this_run=True) for p in proposals]
    report = dict(schema='actual_phase_boundary_wait_feedback/v1', run_id=components['run_id'],
        source_candidate_index=trial['candidate_index'], source_clock_sha256=trial['clock_sha256'],
        source_start_delay_hint_index=hint_index,
        preserved_processing_interval_s=preserved, skipped_previously_tried_anchor_count=len(tried),
        skipped_previously_tried_physical_pose_count=len(tried_poses),
        boundary_context_start_s=contexts,
        selection_rule='Cmax_first_with_conflicting_robot_alternatives_and_new_pose_diversity',
        candidate_count=len(proposals), proposals=proposals, joint_verified=False, geometry_queries=0,
        skipped_anchor_infeasibility_claimed=False)
    return variant, report


def main():
    parser = argparse.ArgumentParser()
    for key in ('components', 'profile', 'source-trial', 'source-result', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args(); read = lambda p: json.loads(p.read_text('utf-8-sig'))
    variant, report = prepare(*map(read, (args.components, args.profile, args.source_trial, args.source_result)), limit=args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('execution_components.json', variant), ('wait_feedback.json', report),
                       ('profile.json', read(args.profile)), ('selected_bridge_components.json', dict(
                            schema='selected_bridge_components/v1', run_id=variant['run_id'],
                            profile_id=variant['profile_id'], records=[]))]:
        (args.output/name).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), 'utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
