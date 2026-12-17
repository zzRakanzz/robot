"""Adaptive checking of linear seven-axis edges with explicit evidence levels.

An optional interval bound can certify an interval. Without such a bound the
verifier returns ``sampled_pass`` after reaching the stated sampling resolution.
The query callback is responsible for the declared scene and process semantics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
from hashlib import sha256
import json
import math
from typing import Callable, Mapping, Sequence


State = tuple[float, ...]


def state(values: Sequence[float]) -> State:
    result = tuple(float(value) for value in values)
    if len(result) != 7 or not all(math.isfinite(value) for value in result):
        raise ValueError("A state must contain finite E1 metres and six joint radians")
    return result


def signature(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class VerificationContext:
    scene_hash: str
    robot_id: str
    tool_id: str
    query_hash: str
    direction_invariant: bool = False

    def __post_init__(self):
        if not all(isinstance(value, str) and value for value in
                   (self.scene_hash, self.robot_id, self.tool_id, self.query_hash)):
            raise ValueError("Scene, robot, tool and query bindings are required")


@dataclass(frozen=True)
class Thresholds:
    body_m: float = .001
    self_m: float = .001
    pair_m: float = .007
    position_m: float = .0015

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in asdict(self).values()):
            raise ValueError("Thresholds must be finite and nonnegative")

    @property
    def clearances(self):
        return {"body": self.body_m, "self": self.self_m, "pair": self.pair_m}


@dataclass(frozen=True)
class StateObservation:
    within_limits: bool
    clearances_m: Mapping[str, float]
    position_error_m: float | None = None
    pairs: Mapping[str, object] = field(default_factory=dict)
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class IntervalBound:
    """Conservative variation bounds relative to either endpoint on an interval.

    For every channel c and any u,v in the interval, the oracle must establish
    abs(clearance_c(u)-clearance_c(v)) <= clearance_drop_m[c]. The position bound
    has the analogous meaning for the target-tracking error. A claim requires a
    nonempty proof identifier. Supplying a bound is the caller's responsibility.
    """
    clearance_drop_m: Mapping[str, float]
    position_error_rise_m: float | None
    proof_id: str


@dataclass(frozen=True)
class FailureWitness:
    kind: str
    alpha: float
    q: State
    measured: float | None
    threshold: float | None
    parts: object = None
    details: Mapping[str, object] = field(default_factory=dict)


@dataclass
class EdgeResult:
    status: str
    context_hash: str
    witness: FailureWitness | None
    samples: list[dict]
    intervals: list[dict]
    minima_m: dict[str, float]
    maximum_position_error_m: float | None
    query_count: int
    state_cache_hits: int
    edge_cache_hit: bool
    resolution: dict

    @property
    def accepted(self):
        return self.status in ("certified_safe", "sampled_pass")

    def to_dict(self):
        return asdict(self)


class AdaptiveEdgeVerifier:
    """Check bounds, process tracking and clearance on a linear q edge.

    query(q, alpha) returns an observation at edge fraction alpha. A time-varying
    peer or process reference must be included in context.query_hash. Mark a
    context direction-invariant only for genuinely static, directionless queries.
    """
    def __init__(self, query: Callable[[State, float], StateObservation],
                 context: VerificationContext, thresholds: Thresholds = Thresholds(),
                 *, max_joint_step_rad: float = .01, max_rail_step_m: float = .004,
                 max_depth: int = 18, max_queries: int = 100_000,
                 interval_bound: Callable[[State, State, float, float], IntervalBound | None] | None = None,
                 interval_bound_id: str | None = None,
                 cache: dict | None = None):
        if (not math.isfinite(max_joint_step_rad) or max_joint_step_rad <= 0 or
                not math.isfinite(max_rail_step_m) or max_rail_step_m <= 0 or
                type(max_depth) is not int or max_depth < 0 or
                type(max_queries) is not int or max_queries < 1):
            raise ValueError("Positive resolution and finite work budgets are required")
        if interval_bound is not None and not interval_bound_id:
            raise ValueError("A cache-bound derivation ID is required for interval bounds")
        self.query = query
        self.context = context
        self.thresholds = thresholds
        self.joint_step = max_joint_step_rad
        self.rail_step = max_rail_step_m
        self.max_depth = max_depth
        self.max_queries = max_queries
        self.interval_bound = interval_bound
        self.cache = {} if cache is None else cache
        self.binding = signature(dict(context=asdict(context), thresholds=asdict(thresholds),
            joint_step=max_joint_step_rad, rail_step=max_rail_step_m, max_depth=max_depth,
            max_queries=max_queries, interval_bound_id=interval_bound_id))

    def verify_edge(self, start: Sequence[float], end: Sequence[float]) -> EdgeResult:
        first, last = state(start), state(end)
        reversed_order = first > last
        canonical = (last, first) if reversed_order else (first, last)
        # Endpoints are canonicalised, while the direction bit keeps alpha and
        # counterexample attribution correct even for a static geometric query.
        direction = reversed_order
        key = ("edge", self.binding, canonical, direction)
        if key in self.cache:
            # Return a fresh record so caller metadata cannot alter the cache.
            result = deepcopy(self.cache[key])
            return EdgeResult(**{**result.__dict__, "edge_cache_hit": True,
                                 "query_count": 0, "state_cache_hits": 0})

        samples = {}
        intervals = []
        queries = hits = 0
        witness = None
        minima = {channel: math.inf for channel in self.thresholds.clearances}
        max_error = None

        def interpolate(alpha):
            return tuple(a + alpha*(b-a) for a,b in zip(first,last,strict=True))

        def observe(alpha):
            nonlocal queries, hits, witness, max_error
            q = interpolate(alpha)
            cache_alpha = 1-alpha if self.context.direction_invariant and reversed_order else alpha
            state_key = ("state", self.binding, canonical, direction, cache_alpha, q)
            if state_key in self.cache:
                observation = self.cache[state_key]
                hits += 1
            else:
                if queries >= self.max_queries:
                    return None
                observation = self.query(q, alpha)
                if not isinstance(observation, StateObservation):
                    raise TypeError("query must return StateObservation")
                self.cache[state_key] = observation
                queries += 1
            if not observation.within_limits:
                witness = FailureWitness("limits", alpha, q, None, None,
                                         details=observation.details)
            else:
                for channel, minimum in self.thresholds.clearances.items():
                    clearance = observation.clearances_m.get(channel)
                    if clearance is None or not math.isfinite(clearance):
                        raise ValueError("Every required clearance channel must be finite")
                    minima[channel] = min(minima[channel], clearance)
                    if clearance < minimum and witness is None:
                        witness = FailureWitness(channel, alpha, q, clearance, minimum,
                            observation.pairs.get(channel), observation.details)
                if observation.position_error_m is not None:
                    error = observation.position_error_m
                    if not math.isfinite(error) or error < 0:
                        raise ValueError("Position error must be finite and nonnegative")
                    max_error = error if max_error is None else max(max_error,error)
                    if error > self.thresholds.position_m and witness is None:
                        witness = FailureWitness("tracking", alpha, q, error,
                            self.thresholds.position_m, details=observation.details)
            samples[alpha] = dict(alpha=alpha, q=q, observation=asdict(observation))
            return observation

        def certified(a,b, left,right):
            if self.interval_bound is None:
                return None
            bound = self.interval_bound(interpolate(a),interpolate(b),a,b)
            if bound is None:
                return None
            if not bound.proof_id:
                raise ValueError("An interval bound must identify its derivation")
            for channel, minimum in self.thresholds.clearances.items():
                drop = bound.clearance_drop_m.get(channel)
                if drop is None or not math.isfinite(drop) or drop < 0:
                    return None
                if max(left.clearances_m[channel],right.clearances_m[channel])-drop < minimum:
                    return None
            errors = (left.position_error_m,right.position_error_m)
            if any(error is not None for error in errors):
                rise = bound.position_error_rise_m
                if (any(error is None for error in errors) or rise is None or
                        not math.isfinite(rise) or rise < 0 or
                        min(errors)+rise > self.thresholds.position_m):
                    return None
            return bound

        left, right = observe(0.), observe(1.)
        unresolved = left is None or right is None
        queue = [(0.,1.,0,left,right)] if not unresolved else []
        while queue and witness is None:
            a,b,depth,left,right = queue.pop()
            proof = certified(a,b,left,right)
            if proof is not None:
                intervals.append(dict(start=a,end=b,level="certified_safe",proof=asdict(proof)))
                continue
            midpoint = (a+b)*.5
            middle = observe(midpoint)
            if middle is None:
                unresolved = True
                break
            if witness is not None:
                break
            q0,q1 = interpolate(a),interpolate(b)
            rail = abs(q1[0]-q0[0])
            angle = max(abs(x-y) for x,y in zip(q0[1:],q1[1:],strict=True))
            if rail <= self.rail_step and angle <= self.joint_step:
                intervals.append(dict(start=a,end=b,level="sampled_pass",
                    rail_span_m=rail,joint_span_rad=angle,midpoint_sampled=True))
            elif depth >= self.max_depth:
                unresolved = True
                intervals.append(dict(start=a,end=b,level="unresolved",reason="maximum_depth"))
                break
            else:
                queue.extend(((midpoint,b,depth+1,middle,right),
                              (a,midpoint,depth+1,left,middle)))
        status = ("failed" if witness is not None else "unresolved" if unresolved else
                  "sampled_pass" if any(row["level"] == "sampled_pass" for row in intervals) else
                  "certified_safe")
        result = EdgeResult(status,self.binding,witness,[samples[a] for a in sorted(samples)],
            intervals,{k:v for k,v in minima.items() if math.isfinite(v)},max_error,queries,hits,False,
            dict(max_joint_span_rad=self.joint_step,max_rail_span_m=self.rail_step,
                 max_depth=self.max_depth,max_queries=self.max_queries,
                 continuous_guarantee=status == "certified_safe"))
        # Budget-limited outcomes may be retried with a different budget binding.
        self.cache[key] = deepcopy(result)
        return result
