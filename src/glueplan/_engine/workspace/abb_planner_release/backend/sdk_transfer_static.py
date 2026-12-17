"""Reuse only scene-bound body/self samples after a change of task owner.

The old common clock and all moving-peer checks are deliberately excluded.
"""
from collections import Counter
import json
from math import ceil, isfinite

from route_reuse_components import task_reference
from sdk_exchange_assignment import _motions
from sdk_gate_exchange import _tools
from shared_route_common_time import fingerprint, motion_path_id

_SHIFTS = [-.001, 0., .001]
_LIMITS = dict(body=.001, self=.001)


def _groups(station):
    mount = station.paper_physical_components['cad_models']['tool_mount.json']
    def group(variant):
        effective = dict(mount, **variant)
        return fingerprint([effective['mesh'], effective['zero_tool_to_robot_matrix']])
    groups = {}
    for symbol, variant in station.tool_variants.items():
        current = group(variant)
        if current != group(mount['variants'][symbol]):
            raise ValueError('Current tool differs from recorded geometry')
        groups[symbol] = current
    return groups


def _edges(robot, path, groups, *, process=False):
    qs, ts, tools = path['q7'], path['time_s'], _tools(path)
    if (not qs or not len(qs) == len(ts) == len(tools) or
            path.get('robot_id', robot) != robot or not all(map(isfinite, ts)) or
            any(len(q) != 7 or not all(map(isfinite, q)) for q in qs)):
        raise ValueError('Incomplete motion')
    if not process:
        flags = path['glue_on']
        if flags is not False and (len(flags) != len(qs) or any(x is not False for x in flags)):
            raise ValueError('Gun state missing or open during travel')
    if len(qs) == 1:
        yield robot, tuple(qs[0]), tuple(qs[0]), groups[tools[0]], groups[tools[0]], 0
    for i, (a, b) in enumerate(zip(qs, qs[1:])):
        dt = ts[i+1] - ts[i]
        if dt <= 0:
            raise ValueError('Non-increasing clock')
        n = max(1, ceil(dt/.025), ceil(abs(a[0]-b[0])/.004),
                *(ceil(abs(u-v)/.01) for u, v in zip(a[1:], b[1:])))
        yield robot, tuple(a), tuple(b), groups[tools[i]], groups[tools[i+1]], n


def _observed(proof, edges, scene, groups, cache):
    """Resolve the recorded observation IDs, including interpolation samples."""
    if (proof['current_required_sampling_complete'] is not True or
            proof['physical_scene'] != scene or sorted(proof['body_shifts_m']) != _SHIFTS or
            proof['thresholds_m'] != _LIMITS or not proof['minimum_body_m'] >= _LIMITS['body'] or
            not proof['minimum_self_m'] >= _LIMITS['self']):
        return False
    file = proof['observation_file']
    if file not in cache:
        with open(file, encoding='utf-8') as handle:
            cache[file] = {row['observation_id']: row for row in map(json.loads, handle)}
    observed = set()
    for key in proof['observation_ids']:
        row = cache[file][key]
        if (row['physical_scene'] != scene or row['valid'] is not True or
                not row['self_clearance_m'] >= _LIMITS['self'] or
                sorted(x['shift_m'] for x in row['body_scenarios']) != _SHIFTS or
                not all(x['clearance_m'] >= _LIMITS['body'] for x in row['body_scenarios'])):
            return False
        observed.add((row['robot_id'], groups[row['tool_symbol']], tuple(row['q7'])))
    for r, a, b, ga, gb, n in edges:
        if (r, ga, a) not in observed or (r, gb, b) not in observed:
            return False
        for i in range(1, n):
            q = tuple(x + (y-x)*(i/n) for x, y in zip(a, b))
            if (r, ga, q) not in observed:
                return False
    return True


def _processes(plan):
    result = {}
    for robot, ops in plan['robot_chains'].items():
        for op in ops:
            task = op['task_id']
            if task in result or op['robot_id'] != robot:
                raise ValueError('Ambiguous process ownership')
            result[task] = (robot, op['mode_id'], op['tool_symbol'], fingerprint(op['process']))
    return result


def transfer_receipt(station, parent, child, receipt, mode, extra):
    """Return a new static receipt or None to require a fresh static check."""
    try:
        return _transfer(station, parent, child, receipt, mode, extra)
    except (AttributeError, KeyError, TypeError, IndexError, ValueError, OSError, OverflowError):
        return None


def _transfer(station, parent, child, receipt, mode, extra):
    profile = station.scenario.profile.to_dict()
    pid = profile['profile_id']
    physical = station.paper_physical_components
    identity = fingerprint(physical)
    source = receipt.get('physical_components_sha256', fingerprint(parent.get('physical_components')))
    if (not physical or source != identity or parent.get('physical_components', physical) != physical or
            not pid == parent['profile_id'] == child['profile_id'] == receipt['profile_id'] or
            parent['scenario_id'] != child['scenario_id'] or
            receipt['schema'] != 'selected_execution_static_receipt/v1' or
            receipt['status'] != 'complete' or receipt['selected_bridge_path_ids'] or
            sorted(receipt.get('body_shifts_m', _SHIFTS)) != _SHIFTS or
            receipt.get('thresholds_m', _LIMITS) != _LIMITS or
            receipt['assignment_id'] != parent['assignment_id'] or
            receipt['execution_component_run_id'] != parent['run_id'] or
            child['assignment_id'] == parent['assignment_id'] or child['run_id'] == parent['run_id'] or
            child.get('missing_connections') or child.get('selected_bridge_path_ids') or
            not parent['robot_chains'].keys() == child['robot_chains'].keys() == profile['robots'].keys()):
        return None
    for plan in (parent, child):
        exits = Counter((r, ops[-1]['task_id']) for r,ops in plan['robot_chains'].items() if ops)
        if exits != Counter((x['robot_id'],x['task_id']) for x in plan['final_exits']):
            return None
    original = Counter((r,k,t,motion_path_id(r,p)) for r,k,t,p in _motions(parent))
    verified = Counter((x['robot_id'],x['kind'],x['task_id'],x['motion_path_id'])
                       for x in receipt['components'] if x['status'] == 'passed')
    if original != verified or len(receipt['components']) != sum(original.values()):
        return None
    task, receiver, tool = mode['task_id'], mode['robot_id'], mode['tool_symbol']
    old, new = _processes(parent), _processes(child)
    donor = old.pop(task)[0]
    expected_id = 'mode:' + fingerprint(dict(task=task, robot=receiver, profile=pid,
                                              process=mode['process']))[:32]
    if (receiver == donor or mode['mode_id'] != expected_id or
            new.pop(task) != (receiver, expected_id, tool, fingerprint(mode['process'])) or old != new or
            mode['target_profile_id'] != pid or mode['body_self_verified'] is not True or
            mode['whole_process_reachable'] is not True or mode['new_numeric_process_pass'] is not True or
            mode['source_task_reference'] != task_reference(station.seams[task])):
        return None
    frames = {r: dict(world_from_base_zero_m=v['world_from_base_zero_m'],
                      e1_world_displacement_per_m=v['e1_world_displacement_per_m'])
              for r,v in profile['robots'].items()}
    scene = fingerprint(dict(physical=physical, frames=frames))
    groups, cache = _groups(station), {}
    process = dict(mode['process'], tool_symbol=tool)
    proof = mode['static_component']
    if (proof['time_invariant_body_self_available'] is not True or
            not _observed(proof, _edges(receiver,process,groups,process=True),scene,groups,cache)):
        return None
    # A directed edge includes the exact lattice of interpolation samples.
    # Matching duration within a tolerance would miss a subdivision boundary.
    known = set()
    for r,k,t,path in _motions(parent):
        if k != 'process' and r in (donor,receiver):
            known.update(_edges(r,path,groups))
    pending, rows, counts = set(), [], Counter()
    for r,k,t,path in _motions(child):
        motion = motion_path_id(r,path)
        if k == 'process':
            origin = 'admitted_mode' if t == task else 'parent'
        else:
            origin = 'directed_samples'
            for edge in _edges(r,path,groups):
                if r not in (donor,receiver):
                    if (r,k,t,motion) not in original:
                        return None
                elif edge not in known:
                    if r != receiver:
                        return None
                    pending.add(edge)
                    counts['new_graph'] += 1
                    continue
                counts['parent'] += 1
        rows.append(dict(robot_id=r,kind=k,task_id=t,motion_path_id=motion,status='passed',
                         source=dict(schema='arm_transfer_static/v1',origin=origin)))
    used = []
    for path in extra:
        if not pending:
            break
        if (path.get('robot_id') != receiver or path.get('profile_id') != pid or
                path.get('body_self_verified') is not True or path.get('current_numeric_pass') is not True):
            continue
        matched = pending.intersection(_edges(receiver,path,groups))
        if matched and _observed(path['static_component'],matched,scene,groups,cache):
            used.append(dict(motion_path_id=motion_path_id(receiver,path),
                             static_component_sha256=fingerprint(path['static_component']),
                             matched_edges=len(matched)))
            pending.difference_update(matched)
    if pending:
        return None
    return dict(schema='selected_execution_static_receipt/v1',status='complete',components=rows,
                assignment_id=child['assignment_id'],execution_component_run_id=child['run_id'],
                profile_id=pid,source_receipt_sha256=fingerprint(receipt),
                physical_components_sha256=identity,mode_id=expected_id,
                process_static_component_sha256=fingerprint(proof),extra_evidence=used,reuse=dict(counts),
                body_shifts_m=[0.,-.001,.001],thresholds_m=dict(_LIMITS),selected_bridge_path_ids=[],
                geometry_queries=0,moving_peer_evidence_inherited=False)
