"""Assign complete, preverified seam routes. Scheduling and joint geometry audits follow."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from rail_profiles import ROBOTS


CLOSED_DOOR_DEFERRED = frozenset(('G_R12_007', 'G_R12_008', 'G_R22_019'))
MIRROR = {'R11': 'R21', 'R21': 'R11', 'R12': 'R22', 'R22': 'R12'}


def identifiers(value, label):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f'{label} must be a list of nonempty identifiers')
    if len(value) != len(set(value)):
        raise ValueError(f'duplicate identifiers in {label}')
    return list(value)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def evidence(ref):
    if isinstance(ref, str):
        return bool(ref.strip())
    return isinstance(ref, dict) and isinstance(ref.get('path'), str) and bool(ref['path'].strip())


def allocate(catalog, *, time_limit_s=60., makespan_slack_s=0., mirror_penalty_s=30.,
             zone_penalty_s=10., air_weight=1., prioritize_mirror=False):
    """Lexicographic coverage, bottleneck workload, then geometry preferences/air travel.

    The upstream catalog is responsible for certifying its proofs and common base/exit
    convention. A reference is a provenance pointer; this solver does not open CAD.
    """
    if not all(finite(v) and v >= 0 for v in (
            time_limit_s, makespan_slack_s, mirror_penalty_s, zone_penalty_s, air_weight)):
        raise ValueError('solver budget, slack and penalty weights must be finite and nonnegative')
    deferred = CLOSED_DOOR_DEFERRED.union(identifiers(catalog.get('deferred_ids', []), 'deferred_ids'))
    active = set(identifiers(catalog['active_ids'], 'active_ids')) - deferred
    preferences = {}
    for s, owners in catalog.get('preferred_robots', {}).items():
        preferences[s] = set(identifiers(owners, f'preferred_robots[{s}]'))
        if preferences[s] - set(ROBOTS):
            raise ValueError(f'unknown preferred robot for {s}')
    pairs = []
    seen_pairs = set()
    for pair in catalog.get('mirror_pairs', []):
        left, right = identifiers(pair, 'mirror pair')
        key = frozenset((left, right))
        if key in seen_pairs:
            raise ValueError(f'duplicate mirror pair {pair}')
        seen_pairs.add(key)
        if left in active and right in active:
            pairs.append((left, right))

    packages, excluded, seen = [], [], set()
    by_seam, by_arm, by_owner = defaultdict(list), defaultdict(list), defaultdict(list)
    for raw in catalog['packages']:
        pid, arm = raw['package_id'], raw['robot_id']
        if not isinstance(pid, str) or not pid.strip() or pid in seen:
            raise ValueError(f'invalid or duplicate package_id {pid!r}')
        seen.add(pid)
        seams = identifiers(raw['seam_ids'], f'{pid}.seam_ids')
        duration, air = raw['duration_s'], raw['air_s']
        if arm not in ROBOTS or not seams or not finite(duration) or not finite(air) or not 0 <= air <= duration or duration <= 0:
            raise ValueError(f'invalid robot, seam list or timing in {pid}')
        refs = raw.get('proof_refs')
        if set(seams) - active:
            reason = 'contains_deferred_or_nonactive_seam'
        elif raw.get('verified', True) is not True or not isinstance(refs, list) or not refs or not all(map(evidence, refs)):
            reason = 'missing_or_unverified_proof'
        else:
            reason = None
        if reason:
            excluded.append(dict(package_id=pid, seam_ids=seams, reason=reason))
            continue
        i = len(packages)
        packages.append(raw)
        by_arm[arm].append(i)
        for s in seams:
            by_seam[s].append(i)
            by_owner[s, arm].append(i)

    n = len(packages)
    clock = n
    width = n + 1 + len(pairs)
    rows, lowers, uppers = [], [], []

    def constrain(terms, lower=-math.inf, upper=math.inf):
        rows.append(terms)
        lowers.append(lower)
        uppers.append(upper)

    for indices in by_seam.values():
        constrain([(i, 1) for i in indices], upper=1)
    for arm in ROBOTS:
        constrain([(i, packages[i]['duration_s']) for i in by_arm[arm]] + [(clock, -1)], upper=0)
    for k, (s, t) in enumerate(pairs):
        for arm in ROBOTS:
            a = by_owner[s, arm]
            b = [i for r in ROBOTS if r != MIRROR[arm] for i in by_owner[t, r]]
            if a and b:
                constrain([(i, 1) for i in a + b] + [(clock + 1 + k, -1)], upper=1)

    cov = np.zeros(width)
    cov[:n] = [len(p['seam_ids']) for p in packages]
    workload = np.zeros(width)
    workload[clock] = 1
    mirror_objective = np.zeros(width)
    mirror_objective[clock + 1:] = 1
    regularizer = np.zeros(width)
    for i, p in enumerate(packages):
        mismatch = sum(bool(preferences.get(s)) and p['robot_id'] not in preferences[s] for s in p['seam_ids'])
        regularizer[i] = zone_penalty_s * mismatch + air_weight * p['air_s']
    regularizer[clock + 1:] = mirror_penalty_s
    integrality = np.ones(width, dtype=int)
    integrality[clock] = 0
    max_values = np.ones(width)
    max_values[clock] = math.inf
    bounds = Bounds(np.zeros(width), max_values)
    start = perf_counter()
    stages, selected = [], []
    floor, ceiling, mirror_cap = 0, math.inf, math.inf

    def loads(selection):
        return {r: sum(packages[i]['duration_s'] for i in selection if packages[i]['robot_id'] == r) for r in ROBOTS}

    def score(stage, choice):
        if stage == 'coverage':
            return -sum(len(packages[i]['seam_ids']) for i in choice)
        if stage == 'bottleneck_workload':
            return max(loads(choice).values())
        if stage == 'mirror':
            return _penalty(choice, packages, pairs, preferences, 1., 0., 0.)
        return _penalty(choice, packages, pairs, preferences, mirror_penalty_s, zone_penalty_s, air_weight)

    def validate(x):
        if x is None or len(x) != width or not np.isfinite(x).all():
            return None
        binary = np.asarray(x)[:n]
        if np.any((binary < -1e-5) | (binary > 1 + 1e-5) | (abs(binary - np.rint(binary)) > 1e-5)):
            return None
        choice = np.flatnonzero(binary > .5).tolist()
        ss = [s for i in choice for s in packages[i]['seam_ids']]
        if (len(ss) != len(set(ss)) or len(ss) < floor or max(loads(choice).values()) > ceiling + 1e-6
                or (math.isfinite(mirror_cap) and score('mirror',choice)>mirror_cap)):
            return None
        return choice

    objectives = [('coverage', -cov)]
    if prioritize_mirror:
        objectives.append(('mirror', mirror_objective))
    objectives.extend([('bottleneck_workload', workload), ('regularization', regularizer)])
    for stage, obj in objectives:
        remaining = time_limit_s - (perf_counter() - start)
        if not n:
            stages.append(dict(stage=stage, status='optimal_empty_pool'))
            continue
        if remaining <= 0:
            stages.append(dict(stage=stage, status='time_limit_no_solver_incumbent'))
            break
        rr, cc, values = [], [], []
        for j, terms in enumerate(rows):
            for col, val in terms:
                rr.append(j)
                cc.append(col)
                values.append(val)
        matrix = coo_matrix((values, (rr, cc)), shape=(len(rows), width)).tocsc()
        stage_start = perf_counter()
        result = milp(obj, integrality=integrality, bounds=bounds,
                      constraints=LinearConstraint(matrix, lowers, uppers),
                      options={'time_limit': remaining, 'mip_rel_gap': 0.0})
        incumbent = validate(result.x)
        proven = result.status == 0 and incumbent is not None
        status = 'optimal' if proven else (
            'limit_with_incumbent' if result.status == 1 and incumbent is not None else
            'limit_no_incumbent' if result.status == 1 else 'solver_failure')
        row = dict(stage=stage, status=status, solver_code=int(result.status), message=str(result.message),
                   solve_s=perf_counter() - stage_start)
        for attr in ('mip_dual_bound', 'mip_gap'):
            value = getattr(result, attr, None)
            if finite(value):
                row[attr] = float(value)
        stages.append(row)
        if incumbent is not None and result.status in (0, 1) and score(stage, incumbent) <= score(stage, selected) + 1e-7:
            selected = incumbent
        row['retained_objective'] = score(stage, selected)
        if not proven:
            break
        if stage == 'coverage':
            floor = int(sum(cov[i] for i in selected))
            constrain([(i, cov[i]) for i in range(n)], floor, floor)
        elif stage == 'mirror':
            mirror_cap = row['retained_objective']
            constrain([(clock + 1 + k, 1) for k in range(len(pairs))], upper=mirror_cap)
        elif stage == 'bottleneck_workload':
            ceiling = max(loads(selected).values()) + makespan_slack_s
            constrain([(clock, 1)], upper=ceiling + 1e-7)

    chosen = [packages[i] for i in selected]
    owners = {s: p['robot_id'] for p in chosen for s in p['seam_ids']}
    ownership = {s: dict(robot_id=p['robot_id'], package_id=p['package_id']) for p in chosen for s in p['seam_ids']}
    violations = [list(pair) for pair in pairs if all(s in owners for s in pair) and MIRROR[owners[pair[0]]] != owners[pair[1]]]
    partial = [list(pair) for pair in pairs if sum(s in owners for s in pair) == 1]
    outside = sorted(s for s, r in owners.items() if preferences.get(s) and r not in preferences[s])
    excluded_by_seam = {s for p in excluded for s in p['seam_ids']}
    coverage_optimal = not n or stages[0]['status'] == 'optimal'
    uncovered = {}
    for s in sorted(active - owners.keys()):
        if not by_seam.get(s):
            reason = 'only_excluded_packages' if s in excluded_by_seam else 'no_verified_package_in_catalog'
        else:
            reason = 'not_selected_in_max_coverage_packing' if coverage_optimal else 'solver_search_incomplete'
        uncovered[s] = reason
    complete = len(stages) == len(objectives) and all(r['status'] in ('optimal', 'optimal_empty_pool') for r in stages)
    service = loads(selected)
    optimum_workload = next((r['retained_objective'] for r in stages
                             if r['stage'] == 'bottleneck_workload' and r['status'] == 'optimal'), None)
    digest = hashlib.sha256(json.dumps(catalog, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                                        allow_nan=False).encode('utf8')).hexdigest()
    return dict(catalog_kind=catalog.get('catalog_kind', 'provided_route_catalog'), profile=catalog.get('profile'),
                canonical_catalog_sha256=digest, input_commands_sha256=catalog.get('commands_sha256'),
                active_count=len(active), coverage=len(owners), deferred_ids=sorted(deferred),
                prioritize_mirror=prioritize_mirror, objective_order=[name for name,_ in objectives],
                solver_stages=stages, lexicographic_optimality_proven=complete, elapsed_s=perf_counter() - start,
                selected_packages=chosen, per_seam=ownership, uncovered=uncovered,
                excluded_packages=excluded, mirror_violations=violations, partial_mirror_pairs=partial,
                outside_preferred_zone=outside, robot_service_load_s=service,
                robot_seam_count={r: sum(v == r for v in owners.values()) for r in ROBOTS},
                min_maximum_service_load_s=0. if not n else optimum_workload,
                service_bottleneck_s=max(service.values()), total_air_s=sum(p['air_s'] for p in chosen),
                weights=dict(mirror_penalty_s=mirror_penalty_s, zone_penalty_s=zone_penalty_s, air_weight=air_weight),
                makespan_slack_s=makespan_slack_s, verified_joint_makespan_s=None,
                requires_joint_scheduling_and_collision_audit=True)


def _penalty(choice, packages, pairs, preferences, mirror, zone, air):
    owners = {s: packages[i]['robot_id'] for i in choice for s in packages[i]['seam_ids']}
    bad_pairs = sum(s in owners and t in owners and MIRROR[owners[s]] != owners[t] for s, t in pairs)
    bad_zones = sum(bool(preferences.get(s)) and r not in preferences[s] for s, r in owners.items())
    return mirror * bad_pairs + zone * bad_zones + air * sum(packages[i]['air_s'] for i in choice)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('catalog', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--time-limit-s', type=float, default=60.)
    cli.add_argument('--makespan-slack-s', type=float, default=0.)
    cli.add_argument('--mirror-penalty-s', type=float, default=30.)
    cli.add_argument('--zone-penalty-s', type=float, default=10.)
    cli.add_argument('--air-weight', type=float, default=1.)
    cli.add_argument('--prioritize-mirror', action='store_true')
    args = cli.parse_args()
    plan = allocate(json.loads(args.catalog.read_text(encoding='utf-8-sig')),
                    time_limit_s=args.time_limit_s, makespan_slack_s=args.makespan_slack_s,
                    mirror_penalty_s=args.mirror_penalty_s, zone_penalty_s=args.zone_penalty_s,
                    air_weight=args.air_weight, prioritize_mirror=args.prioritize_mirror)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
