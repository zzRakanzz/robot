"""Turn current-run pair witnesses into bounded, reversible assignment choices."""
from collections import Counter
from shared_route_common_time import fingerprint


def repair_choices(result,master,modes,temporal):
    """No task or mode is declared unreachable by a timed pair collision.

    Every choice changes just one witnessed mode or one task adjacency in one
    successor search. The unchanged reachable library remains available to
    subsequent searches. Acceptance still requires all common-time checks.
    """
    trials=[t for t in temporal.get('trials',[])if
        t.get('pair_result',{}).get('status')=='conflict' and
        isinstance(t['pair_result'].get('witness'),dict)]
    selected={j['seam_id']:j for j in result['assignments']}
    chains=master['robot_chains']
    def conflict_key(t):
        w=t['pair_result']['witness']
        return tuple((w.get('robot_'+side),w.get('state_'+side,{}).get('seam_id'),
            w.get('state_'+side,{}).get('phase'))for side in('a','b'))
    frequencies=Counter(conflict_key(t)for t in trials)
    trials.sort(key=lambda t:(frequencies[conflict_key(t)],
        t['pair_result'].get('checked_pairs',0),t.get('candidate_index',0)),reverse=True)
    seen=set();choices=[]
    for trial in trials:
        witness=trial['pair_result']['witness']
        for side in('a','b'):
            robot=witness.get('robot_'+side);state=witness.get('state_'+side,{})
            chain=chains.get(robot,[])
            if not chain:continue
            task=state.get('seam_id')
            operation=next((j for j in chain if j['task_id']==task),None)
            if operation is None and str(state.get('owner_id','')).startswith('@initial:'):
                operation=chain[0];task=operation['task_id']
            if operation is None or task not in selected:continue
            common=dict(scope='one_feedback_reassignment',task_id=task,robot_id=robot,
                predecessor_run_id=result['run_id'],predecessor_assignment_id=result['assignment_id'],
                source_candidate_index=trial.get('candidate_index'),
                source_clock_sha256=trial.get('clock_sha256'),witness=witness,
                original_process_geometry_preserved=True,task_unreachability_proven=False)
            candidates=[]
            mode_id=operation['mode_id']
            if any(m['task_id']==task and m['mode_id']!=mode_id for m in modes):
                candidates.append(dict(common,kind='alternative_mode',mode_id=mode_id))
            # Change the witnessed route's predecessor, not the original
            # point order inside the nonpreemptive dispensing task.
            if len(chain)>1:
                if state.get('phase')in('exit','retreat'):
                    connection=[robot,chain[-1]['task_id'],'@initial']
                else:
                    link=operation['transfer']
                    connection=[robot,link['source_task_id'],link['target_task_id']]
                candidates.append(dict(common,kind='alternative_adjacency',connection=connection))
            for choice in candidates:
                choice_id=fingerprint(dict(assignment=result['assignment_id'],kind=choice['kind'],
                    mode_id=choice.get('mode_id'),connection=choice.get('connection')))
                if choice_id in seen:continue
                seen.add(choice_id);choices.append(dict(choice,choice_id=choice_id))
    return choices


def successor_rejection(parent,child,master):
    """A new assignment is exploratory until complete retained paths exist."""
    if not set(parent['covered_task_ids'])<=set(child['covered_task_ids']):
        return 'would_drop_previously_assigned_tasks'
    ancestors=set(parent.get('temporal_repair_ancestor_assignment_ids',[]))|{parent['assignment_id']}
    if child['assignment_id']in ancestors:return 'assignment_already_tried'
    if any(not row['transfer']['path_available']for chain in master['robot_chains'].values()for row in chain):
        return 'requires_unplanned_air_connection'
    if any('path_id'not in row for row in master['pending_final_exits']):
        return 'requires_unplanned_final_exit'
    if child['planning_profile_id']!=parent['planning_profile_id']or child['constraint']!=parent['constraint']:
        return 'scenario_or_constraint_changed'
    return None
