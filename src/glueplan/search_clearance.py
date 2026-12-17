"""Scalar station clearance for search. Full diagnostics use check_static."""
from dataclasses import replace


def search_clearance(geo, *, body=None):
    """Test the last interfering part first. Never reuse a pose decision."""
    first = {}
    previous=None
    consecutive=0

    cap=.0012
    def clearance(robot, tool, q):
        nonlocal previous,consecutive
        geo.ensure_body()
        arm = geo.arm(robot, tool)
        key = robot, tool
        query=geo.body
        if body is not None:
            # Wide per-link bounds repay the extra work on dense runs.
            # Sparse guesses go directly to the usual exact query.
            if (previous is not None and previous[0]==key
                    and abs(previous[1][0]-q[0])<=.00101
                    and max(abs(previous[1][1:]-q[1:]))<=.00201):
                consecutive+=1
            else:
                consecutive=0
            previous=key,q.copy()
            if consecutive>=3:
                query=body
        own = geo.geometry.self_clearance(geo.geometry.pose(arm, q), cap_m=cap)
        if not own.distance_m >= .001:
            return -1.

        def body_gap(model):
            pose = geo.full_geometry.pose(model, q)
            if key in first:
                pose = replace(pose, parts=tuple(sorted(
                    pose.parts, key=lambda p: p.name != first[key])))
            value, pair, status = query.clearance(pose)
            if status != 'separated' or not value >= .001:
                if pair:
                    first[key] = pair[0]
                return -1.
            return value

        nominal = body_gap(arm)
        if nominal < 0:
            return -1.
        if nominal >= .0022:
            return min(own.distance_m, nominal-.001)
        result = min(own.distance_m, nominal)
        for offset in (-.001, .001):
            base = arm.base_zero.copy()
            base[1,3] -= offset
            shifted = body_gap(replace(arm, base_zero=base))
            if shifted < 0:
                return -1.
            result = min(result, shifted)
        return result

    clearance.upper_bound_m=cap
    return clearance
