"""Geometry-only tool preference features and NumPy ranking; no feasibility claim."""
from pathlib import Path
import hashlib
import math
import numpy as np

FEATURE_VERSION = "curve_tool_preference/v1"
ARCHITECTURE = "shared_curve_tool_cross_attention/v1"
CURVE_DIM = 7  # normalized xyz, unit tangent, normalized arc position
TOOL_DIM = 6  # CAD-frame physical tip / 0.1 m, unit physical spray axis
TIP_SCALE_M = 0.1


def encode_row(row):
    """Read only the explicit geometry whitelist, never labels or audit identifiers.

    Coordinates are already normalized by the dataset's vehicle bounding box.
    Neither tool order nor a tool/robot/task name becomes a learned feature.
    """
    features = row["features"]
    points = np.asarray(features["curve_points_normalized"], dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("A curve needs at least two finite normalized xyz points")
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    total = float(lengths.sum())
    if not total > 0.:
        raise ValueError("A zero-length curve has no defined tangent")
    # At a turn use the two adjacent segments. A hairpin's zero secant uses its
    # outgoing segment; repeated vertices use the nearest nonzero real segment.
    tangent = np.empty_like(points)
    tangent[0], tangent[-1] = delta[0], delta[-1]
    tangent[1:-1] = points[2:] - points[:-2]
    for index in np.flatnonzero(np.linalg.norm(tangent, axis=1) == 0.):
        usable = np.flatnonzero(lengths > 0.)
        chosen = usable[np.argmin(np.abs(usable - min(index, len(delta) - 1)))]
        tangent[index] = delta[chosen]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    arc = np.concatenate(([0.], np.cumsum(lengths))) / total
    curve = np.column_stack((points, tangent, arc))
    tools = []
    for candidate in features["candidates"]:
        tip = np.asarray(candidate["tip_m"], dtype=np.float64)
        axis = np.asarray(candidate["axis_unit"], dtype=np.float64)
        if (tip.shape != (3,) or axis.shape != (3,)
                or not np.isfinite(tip).all() or not np.isfinite(axis).all()
                or not float(np.linalg.norm(axis)) > 0.):
            raise ValueError("Each candidate needs a finite physical tip and nonzero axis")
        tools.append(np.concatenate((tip / TIP_SCALE_M, axis / np.linalg.norm(axis))))
    if not tools:
        raise ValueError("No legal tool candidates were supplied")
    values = (curve.astype(np.float32), np.asarray(tools, dtype=np.float32))
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("Geometry is outside the finite feature range")
    return values


def preference_indices(row, candidate_count):
    """A masked human selection is a relative preference, never a collision label."""
    preference = row.get("preference", {})
    if preference.get("label_mask") is not True:
        return None
    if preference.get("semantics") != "human_demonstrated_preference_not_feasibility":
        raise ValueError("Unknown preference label semantics")
    chosen = preference.get("chosen_indices", [])
    if (not isinstance(chosen, list) or not chosen
            or any(type(index) is not int or not 0 <= index < candidate_count for index in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("Chosen indices must be a nonempty distinct subset of candidates")
    return tuple(chosen)


def _softmax(value, axis=-1):
    shifted = value - np.max(value, axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=axis, keepdims=True)


class ToolPreferenceRanker:
    """Scores and a stable permutation of ALL caller-admitted physical tools.

    Softmax values are conditional human-selection preferences in this candidate
    set. They are not calibrated physical reachability/collision probabilities.
    """
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            saved = {key: data[key].copy() for key in data.files}
        if (saved.pop("feature_version").item() != FEATURE_VERSION
                or saved.pop("architecture").item() != ARCHITECTURE):
            raise ValueError("The tool preference model has a different feature contract")
        self.hidden = int(saved.pop("hidden").item())
        if self.hidden < 1 or float(saved.pop("tip_scale_m").item()) != TIP_SCALE_M:
            raise ValueError("Invalid model dimensions or tool units")
        self.training_dataset_sha256 = str(saved.pop("training_dataset_sha256").item())
        self.weights = saved
        sizes = {"curve_encoder": (self.hidden, CURVE_DIM),
                 "tool_encoder": (self.hidden, TOOL_DIM),
                 "query": (self.hidden, self.hidden), "key": (self.hidden, self.hidden),
                 "value": (self.hidden, self.hidden),
                 "head.0": (self.hidden, 4 * self.hidden), "head.2": (1, self.hidden)}
        expected = set()
        for name, (out_size, in_size) in sizes.items():
            for suffix, shape in ((".weight", (out_size, in_size)), (".bias", (out_size,))):
                key = name + suffix
                expected.add(key)
                if key not in saved or saved[key].shape != shape or not np.isfinite(saved[key]).all():
                    raise ValueError("Invalid exported weight: " + key)
        if set(saved) != expected:
            raise ValueError("Unexpected weights in tool preference checkpoint")

    def _linear(self, name, value):
        return value @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def scores(self, row):
        curve, tools = encode_row(row)
        curve_h = np.tanh(self._linear("curve_encoder", curve))
        tools_h = np.tanh(self._linear("tool_encoder", tools))
        attention = _softmax(self._linear("query", tools_h)
                             @ self._linear("key", curve_h).T / math.sqrt(self.hidden))
        context = attention @ self._linear("value", curve_h)
        pooled = np.concatenate((curve_h.mean(0), curve_h.max(0)))
        joined = np.concatenate((tools_h, context,
                                 np.broadcast_to(pooled, (len(tools), 2 * self.hidden))), axis=1)
        scores = self._linear("head.2", np.tanh(self._linear("head.0", joined))).reshape(-1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite tool preference score")
        return scores

    def rank(self, row):
        scores = self.scores(row)
        order = np.argsort(-scores, kind="stable").tolist()
        result = {"candidate_indices": order, "scores": scores.tolist(),
                  "preference_probabilities": _softmax(scores).tolist(),
                  "model_sha256": self.model_sha256, "feature_version": FEATURE_VERSION,
                  "candidate_count": len(scores), "all_candidates_retained": True,
                  "physical_acceptance_claimed": False,
                  "probability_semantics": "conditional_demonstrated_tool_preference"}
        names = row.get("audit", {}).get("candidate_tool_symbols")
        if names is not None:
            if len(names) != len(scores):
                raise ValueError("Audit tool names do not match the candidate count")
            result["tool_order"] = [names[index] for index in order]
        return result

    def rank_tools(self, points_m, vehicle_bounds_m, tool_variants):
        """Planner adapter: actual curve/bbox plus name -> physical CAD variant.

        The extractor's pure standard-library arc sampler is shared to avoid a
        second sampling contract. Names map outputs only; candidate order is
        caller order, and every supplied variant is returned exactly once.
        """
        from extract_strategy_demonstrations import resample
        points = np.asarray(points_m, dtype=np.float64)
        bounds = np.asarray(vehicle_bounds_m, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or bounds.shape != (2, 3) or not np.isfinite(points).all()
                or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0])):
            raise ValueError("Invalid registered curve or vehicle bounding box")
        scale = float(np.max((bounds[1] - bounds[0]) / 2.))
        if not scale > 0. or not isinstance(tool_variants, dict) or not tool_variants:
            raise ValueError("A nondegenerate vehicle bbox and physical tool variants are required")
        sampled, _ = resample(points.tolist(), 16)
        normalized = (np.asarray(sampled) - (bounds[0] + bounds[1]) / 2.) / scale
        names = list(tool_variants)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Tool names are required for output mapping")
        row = {"features": {"curve_points_normalized": normalized.tolist(),
                 "candidates": [{"tip_m": tool_variants[name]["physical_tip_tool_m"],
                                 "axis_unit": tool_variants[name]["spray_axis_tool_xyz"]}
                                for name in names]},
               "audit": {"candidate_tool_symbols": names}}
        result = self.rank(row)
        return {"ordered_tools": result["tool_order"],
                "scores": dict(zip(names, result["scores"])),
                "preference_probabilities": dict(zip(names, result["preference_probabilities"])),
                "identity": {"model_sha256": self.model_sha256, "feature_version": FEATURE_VERSION,
                    "architecture": ARCHITECTURE, "training_dataset_sha256": self.training_dataset_sha256,
                    "candidate_count": len(names), "all_candidates_retained": True,
                    "physical_acceptance_claimed": False,
                    "probability_semantics": "conditional_demonstrated_tool_preference"}}
