"""NumPy tool ordering plus relative TCP style; all candidates still require physics."""
from pathlib import Path
import hashlib
import math
import numpy as np
from tool_preference_ranker import FEATURE_VERSION, CURVE_DIM, TOOL_DIM, TIP_SCALE_M, encode_row

ARCHITECTURE = "shared_curve_tool_relative_direction/v1"
LABEL_VERSION = "relative_endpoint_strategy/v1"
LOG_RATIO_SCALE = 2.0
STYLE_COS_SCALE = 0.25
STYLE_LOG_RATIO_SCALE = 1.0


def relative_move_descriptor(move_vector, tangent, seam_length_m):
    """Use forward EXECUTION motion; reverse search must map its sign accordingly."""
    moving, tangent = np.asarray(move_vector, float), np.asarray(tangent, float)
    if moving.shape != (3,) or tangent.shape != (3,):
        raise ValueError("Relative motion and tangent must be xyz vectors")
    length = float(seam_length_m)
    distance, tangent_length = float(np.linalg.norm(moving)), float(np.linalg.norm(tangent))
    if (not np.isfinite(moving).all() or not np.isfinite(tangent).all()
            or not math.isfinite(length) or not math.isfinite(distance) or not math.isfinite(tangent_length)
            or length <= 0. or distance <= 0. or tangent_length <= 0.):
        return None
    return dict(cos=float(np.clip((moving / distance) @ (tangent / tangent_length), -1., 1.)),
                log_ratio=math.log(distance) - math.log(length))


def style_score(prediction, descriptor):
    """Fixed pre-evaluation style score; not a density of physical feasibility."""
    if prediction is None or descriptor is None:
        return None
    values = [float(value[key]) for value in (prediction, descriptor) for key in ("cos", "log_ratio")]
    if not all(math.isfinite(value) for value in values):
        return None
    return -0.5 * (((values[0] - values[2]) / STYLE_COS_SCALE) ** 2
                   + ((values[1] - values[3]) / STYLE_LOG_RATIO_SCALE) ** 2)


def _softmax(value, axis=-1):
    exp = np.exp(value - np.max(value, axis=axis, keepdims=True))
    return exp / exp.sum(axis=axis, keepdims=True)


class ToolDirectionRanker:
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            weights = {name: archive[name].copy() for name in archive.files}
        if (weights.pop("feature_version").item() != FEATURE_VERSION
                or weights.pop("architecture").item() != ARCHITECTURE
                or weights.pop("label_version").item() != LABEL_VERSION):
            raise ValueError("Incompatible relative direction model")
        self.hidden = int(weights.pop("hidden").item())
        self.training_dataset_sha256 = str(weights.pop("training_dataset_sha256").item())
        if (self.hidden < 1 or float(weights.pop("tip_scale_m").item()) != TIP_SCALE_M
                or float(weights.pop("log_ratio_decode_scale").item()) != LOG_RATIO_SCALE):
            raise ValueError("Invalid dimensions or feature units")
        expected = set()
        sizes = {"curve_encoder": (self.hidden, CURVE_DIM), "tool_encoder": (self.hidden, TOOL_DIM),
                 "query": (self.hidden, self.hidden), "key": (self.hidden, self.hidden),
                 "value": (self.hidden, self.hidden), "head.0": (self.hidden, 4 * self.hidden),
                 "head.2": (5, self.hidden)}
        for name, (out_size, in_size) in sizes.items():
            for suffix, shape in ((".weight", (out_size, in_size)), (".bias", (out_size,))):
                key = name + suffix
                expected.add(key)
                if key not in weights or weights[key].shape != shape or not np.isfinite(weights[key]).all():
                    raise ValueError("Invalid direction weight: " + key)
        if set(weights) != expected:
            raise ValueError("Unexpected direction weights")
        self.weights = weights

    def _linear(self, name, value):
        return value @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def predict_raw(self, row):
        curve, tools = encode_row(row)
        c = np.tanh(self._linear("curve_encoder", curve))
        t = np.tanh(self._linear("tool_encoder", tools))
        attention = _softmax(self._linear("query", t) @ self._linear("key", c).T / math.sqrt(self.hidden))
        context = attention @ self._linear("value", c)
        pooled = np.concatenate((c.mean(0), c.max(0)))
        joined = np.concatenate((t, context, np.broadcast_to(pooled, (len(t), 2 * self.hidden))), -1)
        output = self._linear("head.2", np.tanh(self._linear("head.0", joined)))
        if not np.isfinite(output).all():
            raise ValueError("Non-finite preference/direction prediction")
        return output

    def rank(self, row):
        raw = self.predict_raw(row)
        styles = [dict(approach=dict(cos=float(np.tanh(value[1])), log_ratio=float(LOG_RATIO_SCALE * value[2])),
                       retreat=dict(cos=float(np.tanh(value[3])), log_ratio=float(LOG_RATIO_SCALE * value[4])))
                  for value in raw]
        order = np.argsort(-raw[:, 0], kind="stable").tolist()
        result = dict(candidate_indices=order, scores=raw[:, 0].tolist(),
            preference_probabilities=_softmax(raw[:, 0]).tolist(), relative_strategy=styles,
            identity=dict(model_sha256=self.model_sha256, training_dataset_sha256=self.training_dataset_sha256,
                feature_version=FEATURE_VERSION, architecture=ARCHITECTURE, label_version=LABEL_VERSION,
                candidate_count=len(raw), all_candidates_retained=True, physical_acceptance_claimed=False,
                style_cos_scale=STYLE_COS_SCALE, style_log_ratio_scale=STYLE_LOG_RATIO_SCALE,
                style_semantics="relative_intended_TCP_motion_style_not_feasibility"))
        names = row.get("audit", {}).get("candidate_tool_symbols")
        if names is not None:
            if len(names) != len(raw) or len(set(names)) != len(names):
                raise ValueError("Audit names must map each physical candidate once")
            result.update(tool_order=[names[index] for index in order],
                          relative_strategy_by_tool=dict(zip(names, styles)))
        return result

    def rank_tools(self, points_m, vehicle_bounds_m, tool_variants):
        from extract_strategy_demonstrations import resample
        points, bounds = np.asarray(points_m, float), np.asarray(vehicle_bounds_m, float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or bounds.shape != (2, 3) or not np.isfinite(points).all()
                or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0])):
            raise ValueError("Invalid registered curve or bbox")
        scale = float(np.max((bounds[1] - bounds[0]) / 2.))
        if not scale > 0. or not isinstance(tool_variants, dict) or not tool_variants:
            raise ValueError("A nondegenerate bbox and physical variants are required")
        sampled, _ = resample(points.tolist(), 16)
        normalized = (np.asarray(sampled) - (bounds[0] + bounds[1]) / 2.) / scale
        names = list(tool_variants)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Physical tools need names for output mapping")
        row = dict(features=dict(curve_points_normalized=normalized.tolist(), candidates=[
            dict(tip_m=tool_variants[name]["physical_tip_tool_m"],
                 axis_unit=tool_variants[name]["spray_axis_tool_xyz"]) for name in names]),
            audit=dict(candidate_tool_symbols=names))
        result = self.rank(row)
        return dict(ordered_tools=result["tool_order"], scores=dict(zip(names, result["scores"])),
                    preference_probabilities=dict(zip(names, result["preference_probabilities"])),
                    relative_strategy_by_tool=result["relative_strategy_by_tool"], identity=result["identity"])
