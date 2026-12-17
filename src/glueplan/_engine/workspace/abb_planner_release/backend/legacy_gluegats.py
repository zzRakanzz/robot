"""Run the original 0.6.5 GlueGATS policy on ABB ownership candidates."""

from itertools import combinations
from math import dist, isclose, isfinite
from time import perf_counter


def _position(robot, rail_sign):
    from kinematics import np
    x,y,z=robot['base_zero_xyz_m']
    matrix=np.asarray(robot['world_from_base_zero_m'],dtype=float)
    axis=np.asarray(robot['e1_world_displacement_per_m'],dtype=float)
    if (matrix.shape!=(4,4)or not np.isfinite(matrix).all()
            or axis.shape!=(3,)or not np.array_equal(axis,[rail_sign,0.,0.])
            or not np.allclose(matrix[3],[0.,0.,0.,1.],rtol=0.,atol=1e-10)
            or not np.allclose(matrix[:3,3],[x,y,z],rtol=0.,atol=1e-10)
            or not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),rtol=0.,atol=1e-10)
            or abs(float(np.linalg.det(matrix[:3,:3]))-1.)>1e-10):
        raise ValueError('Inconsistent explicit ABB base or E1 axis: '+robot['robot_id'])
    preview=matrix.copy();preview[:3,3]+=axis*robot['preview_e1_m']
    supplied=robot.get('preview_world_from_base_m')
    if supplied is not None and not np.allclose(supplied,preview,rtol=0.,atol=1e-10):
        raise ValueError('Inconsistent explicit ABB preview: '+robot['robot_id'])
    return preview[:3,3].tolist()


def score_gluegats(options, fixed, *, seams, robots, dispense_speed_m_s, rail_sign_by_robot):
    """Score each supplied ABB task–robot pair with original 3-robot inference."""
    # The packaged station adds its private numerical dependencies before NumPy imports.
    from kinematics import np
    from vendor.gluegats.weldgats_numpy import PAD_SLOTS, WeldGATSModel, build_graph, seam_arc_midpoint

    if not isfinite(dispense_speed_m_s) or dispense_speed_m_s <= 0:
        raise ValueError("Invalid ABB process speed or E1 axis sign for GlueGATS")
    robot_ids = tuple(fixed)
    if (not isinstance(rail_sign_by_robot,dict)or set(rail_sign_by_robot)!=set(robot_ids)
            or any(type(v)not in(int,float)or v not in(-1,1)for v in rail_sign_by_robot.values())):
        raise ValueError("One explicit E1 sign per execution robot is required")
    robot_records = {row["robot_id"]: row for row in robots}
    if len(robot_ids) != 4 or len(robot_records) != len(robots) or set(robot_ids) != set(robot_records):
        raise ValueError("GlueGATS ABB adaptation requires four consistent source robot records")
    geometry = {row.get("seam_id", row.get("segment_id")): row for row in seams}
    if len(geometry) != len(seams) or not set(options) <= set(geometry):
        raise ValueError("Missing or duplicate ABB whole-seam geometry for GlueGATS")
    if not options:
        return {}, {"gat_context_graph_count": 0, "gat_candidate_score_count": 0}

    start = perf_counter()
    seam_ids = tuple(sorted(options))
    positions, durations = [], []
    for sid in seam_ids:
        row = geometry[sid]
        points = row.get("points_m")
        if points is None:
            points = [node["xyz_m"] for node in row["nodes"]]
        positions.append(seam_arc_midpoint(points))
        length = sum(dist(a, b) for a, b in zip(points, points[1:]))
        if "length_m" in row and not isclose(length, row["length_m"], rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"ABB seam length differs from full source polyline: {sid}")
        durations.append(length / dispense_speed_m_s)
    positions = np.asarray(positions)
    durations = np.asarray(durations)
    bases = np.asarray([_position(robot_records[rid], rail_sign_by_robot[rid]) for rid in robot_ids])
    yaws = np.asarray([robot_records[rid]["base_zero_yaw_deg"] for rid in robot_ids])
    choice_robots = [{c["robot_id"] for c in options[sid]} for sid in seam_ids]
    if any(not owners or owners - set(robot_ids) for owners in choice_robots):
        raise ValueError("GlueGATS received a seam with missing or unknown ABB robot choices")
    candidate_mask = np.asarray([[rid in owners for owners in choice_robots] for rid in robot_ids])

    # 0.6.5 groups spatial neighbors into up-to-80-seam graphs to keep the
    # checkpoint's input shape intact. Every 3-of-4 ABB context is considered.
    spatial_order = np.lexsort((positions[:, 2], positions[:, 1], positions[:, 0]))
    preference_sums = np.zeros(candidate_mask.T.shape)
    preference_counts = np.zeros(candidate_mask.T.shape, dtype=int)
    contexts = []
    model = WeldGATSModel()
    for triplet in combinations(range(len(robot_ids)), 3):
        group = list(triplet)
        eligible = spatial_order[candidate_mask[group][:, spatial_order].any(axis=0)]
        for offset in range(0, len(eligible), PAD_SLOTS):
            indices = eligible[offset:offset + PAD_SLOTS]
            active = candidate_mask[np.ix_(group, indices)]
            graph = build_graph(positions[indices], durations[indices], bases[group],
                                np.radians(yaws[group]), active)
            logp = model.forward(graph, mode="greedy")["log_probs"][:len(indices)].astype(float)
            # Remove each triplet's normalization constant. Masked choices
            # carry -1e9 in the model and do not enter the means or averages.
            centered = logp - (np.where(active.T, logp, 0).sum(axis=1) / active.sum(axis=0))[:, None]
            preference_sums[np.ix_(indices, group)] += np.where(active.T, centered, 0)
            preference_counts[np.ix_(indices, group)] += active.T
            contexts.append({
                "robot_ids": [robot_ids[i] for i in triplet],
                "seam_ids": [seam_ids[i] for i in indices],
            })
    if np.any(candidate_mask.T & (preference_counts == 0)):
        raise ValueError("A supplied ABB ownership candidate was not scored by the checkpoint")
    preferences = {
        (seam_ids[t], robot_ids[r]): float(preference_sums[t, r] / preference_counts[t, r])
        for t, r in zip(*np.nonzero(candidate_mask.T))
    }
    return preferences, {
        "policy": "0.6.5 GlueGATS original WeldGATS NumPy checkpoint, four 3-of-4 contexts",
        "checkpoint_sha256": model.checkpoint_sha256,
        "weights_file_sha256": model.manifest["weights_file_sha256"],
        "checkpoint_retrained_for_abb": False,
        "checkpoint_robot_slots": 3,
        "checkpoint_graph_task_slots": PAD_SLOTS,
        "gat_context_graph_count": len(contexts),
        "gat_context_graphs": contexts,
        "gat_candidate_score_count": len(preferences),
        "gat_nonzero_preference_count": sum(abs(value) > 1e-12 for value in preferences.values()),
        "gat_preference_min": min(preferences.values()),
        "gat_preference_max": max(preferences.values()),
        "gat_candidate_context_evaluations": int(preference_counts.sum()),
        "gat_preference_definition": "mean of feasible centered greedy-decoder log probabilities across triplets",
        "task_duration_feature": "ABB whole-seam polyline length divided by process TCP speed limit",
        "robot_base_feature": "current effective_source world_from_base_zero applied to local E1; original preview is provenance only",
        "candidate_mask_evidence": "verified ABB owners where available, otherwise provisional rail screening",
        "policy_has_collision_evidence": False,
        "fixed_verified_routes_are_not_rescored": True,
        "multiple_verified_owners_are_scored": True,
        "inference_wall_s": perf_counter() - start,
    }


def solve_gluegats(options, fixed, *, seams, robots, dispense_speed_m_s, rail_sign_by_robot):
    """Use ABB screening loads as the common makespan objective, with learned preferences."""
    from legacy_optimizers import solve_cpsat

    preferences, inference = score_gluegats(
        options, fixed, seams=seams, robots=robots,
        dispense_speed_m_s=dispense_speed_m_s, rail_sign_by_robot=rail_sign_by_robot,
    )
    assigned, details = solve_cpsat(options, fixed, preferences=preferences)
    return assigned, {
        **details,
        "solver": "GlueGATS four-triplet policy + " + details.get("solver", "OR-Tools CP-SAT"),
        "gluegats": {
            **inference,
            "allocation_scope": "ABB ownership among supplied verified or provisional candidates",
            "objective_scope": "maximum of four estimated loads including fixed verified work",
        },
    }
