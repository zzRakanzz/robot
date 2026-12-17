"""Reuse numeric timing decisions, without inheriting geometric acceptance.

An air-node wait is portable only when the entire directed air path, tools and
original node times match. Task names are deliberately excluded from matching.
All proposed timing controls still require a new joint-clock verification.
"""
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _seconds(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Timing controls require finite nonnegative seconds")
    return float(value)


def _paths(execution):
    groups = defaultdict(dict)
    for event in execution["common_clock"]["original_events"]:
        if event.get("event_code") != "PATH_SAMPLE" or "air_source_node_index" not in event:
            continue
        if event.get("glue_on") is not False:
            raise ValueError("Air wait anchor must have the gun off")
        index = event["air_source_node_index"]
        if type(index) is not int or index < 0:
            raise ValueError("Invalid original air-node index")
        key = event["robot_id"], event["owner_id"]
        value = [event["q7"], event["tool_symbol"], event["air_source_time_s"]]
        if index in groups[key] and groups[key][index] != value:
            raise ValueError("Ambiguous air-node geometry")
        groups[key][index] = value
    result = {}
    for key, nodes in groups.items():
        indices = sorted(nodes)
        if indices != list(range(len(indices))):
            raise ValueError("Air path must contain every original node")
        result[key] = (_digest([nodes[i] for i in indices]), set(indices))
    return result


def project_timing_seed(source_execution, target_execution,*,match_wait_anchors=False):
    """Project an old execution's delays/waits onto a current motion proposal.

    Inputs are JSON-compatible executions returned by the ABB composer. The
    complete shared profile must match, including bases, initial axes, rails
    and motion limits. Changed or ambiguous air paths lose their old waits.
    With match_wait_anchors, a changed air path can propose the same wait at
    its unique unchanged pose and tool within the same air operation. Such
    proposals also require a new complete joint-clock check.
    The result is a search seed, never a verified schedule.
    """
    source_profile = source_execution["native_request"]["shared_profile"]
    target_profile = target_execution["native_request"]["shared_profile"]
    if _digest(source_profile) != _digest(target_profile):
        raise ValueError("Timing projection requires an identical shared profile")
    robots = sorted(target_profile["robots"])
    delays = {r: _seconds(source_execution.get("start_delays_s", {}).get(r, 0.))
              for r in robots}
    old_paths, new_paths = _paths(source_execution), _paths(target_execution)
    old_matches, new_matches = defaultdict(list), defaultdict(list)
    for (r, owner), (sig, _) in old_paths.items():
        old_matches[r, sig].append(owner)
    for (r, owner), (sig, _) in new_paths.items():
        new_matches[r, sig].append(owner)
    waits, retained, discarded = {}, [], []
    for robot, owners in source_execution.get("air_node_waits_s", {}).items():
        for owner, values in owners.items():
            key = robot, owner
            basis = old_paths.get(key)
            matches = new_matches.get((robot, basis[0]), []) if basis else []
            unique = basis and len(old_matches[robot, basis[0]]) == len(matches) == 1
            for index, seconds in values.items():
                amount = _seconds(seconds)
                if str(index) != str(int(index)) or int(index) < 0:
                    raise ValueError("Invalid air wait index")
                if not amount:
                    continue
                record = dict(robot_id=robot, source_owner_id=owner,
                              source_node_index=int(index), seconds=amount)
                target_index=int(index);mapping='identical_directed_air_path'
                if not unique and match_wait_anchors:
                    old_nodes=[e for e in source_execution['common_clock']['original_events']
                        if e.get('event_code')=='PATH_SAMPLE'and e.get('robot_id')==robot
                        and e.get('owner_id')==owner and e.get('air_source_node_index')==int(index)]
                    matches_by_index={}
                    if old_nodes:
                        anchor=old_nodes[0]
                        for node in target_execution['common_clock']['original_events']:
                            if (node.get('event_code')=='PATH_SAMPLE'and node.get('glue_on')is False
                                and node.get('robot_id')==robot and node.get('owner_id')==owner
                                and node.get('tool_symbol')==anchor['tool_symbol']
                                and 'air_source_node_index'in node and len(node['q7'])==len(anchor['q7'])
                                and all(abs(a-b)<=1e-12 for a,b in zip(node['q7'],anchor['q7']))):
                                matches_by_index[node['air_source_node_index']]=node
                    if len(matches_by_index)==1:
                        target_index=next(iter(matches_by_index));matches=[owner];unique=True
                        mapping='same_air_operation_unique_pose_and_tool'
                if unique and basis and int(index) in basis[1]:
                    target_owner = matches[0]
                    waits.setdefault(robot, {}).setdefault(target_owner, {})[str(target_index)] = amount
                    retained.append(dict(record, target_owner_id=target_owner,
                                         target_node_index=target_index,anchor_mapping=mapping,
                                         directed_path_sha256=basis[0]))
                else:
                    discarded.append(dict(record, reason="changed_missing_or_ambiguous_air_path"))
    return dict(schema="glueplan_numeric_timing_seed/v1", start_delays_s=delays,
                air_node_waits_s=waits, retained_waits=retained, discarded_waits=discarded,
                shared_profile_sha256=_digest(target_profile),
                source_clock_sha256=source_execution["common_clock"].get("clock_sha256"),
                target_clock_sha256=target_execution["common_clock"].get("clock_sha256"),
                accepted=False, joint_verified=False, requires_new_all_pair_check=True)
def merge_timing_hint_sets(*collections):
    """Merge proposals for already-bound identical commands without reindexing.

    A delay, its node waits and its source stay one record. These are proposals;
    no feasibility or geometry evidence is carried by merging them.
    """
    from copy import deepcopy
    import json
    delays=[];waits=[];sources=[];seen=set()
    for value in collections:
        ds=value.get('start_delay_hints_s',[])
        ws=value.get('start_air_node_wait_hints_s',[])
        ss=value.get('start_delay_hint_sources',[])
        if len(ws)>len(ds)or len(ss)>len(ds):raise ValueError('Timing hint controls lack paired delay proposals')
        for i,d in enumerate(ds):
            w=ws[i]if i<len(ws)else{};s=ss[i]if i<len(ss)else{}
            key=json.dumps([d,w,s],sort_keys=True,separators=(',',':'),allow_nan=False)
            if key in seen:continue
            seen.add(key);delays.append(deepcopy(d));waits.append(deepcopy(w));sources.append(deepcopy(s))
    return dict(start_delay_hints_s=delays,start_air_node_wait_hints_s=waits,start_delay_hint_sources=sources)


