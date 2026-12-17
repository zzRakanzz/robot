"""Neural ordering of existing contact-guided air actions; no geometry verdict."""
from pathlib import Path
import hashlib
import numpy as np

FEATURE_VERSION = "air_contact_axis_graph/v1"
AXIS_DIM, CONSTRAINT_DIM, EDGE_DIM, GLOBAL_DIM = 8, 5, 3, 8



def registered_e1(profile, robot):
    """Return (reverse_for_neural_input, reason_if_unknown) for this ABB rail.

    The supplied checkpoints were trained with E1 increasing along workpiece -X.
    Only the ALL-X station contract is supported by these frozen weights.
    """
    try:
        direction = np.asarray(profile['robots'][robot]['e1_world_displacement_per_m'], dtype=float)
        transform = np.asarray(profile['world_from_workpiece_m'], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None, f'{robot}: missing E1 or workpiece registration'
    x = np.array([1., 0., 0.])
    def on_x(v):
        return np.allclose(np.abs(v), x, rtol=0., atol=1.e-12)
    if direction.shape != (3,) or transform.shape != (4, 4) or not on_x(direction):
        return None, f'{robot}: expected a registered world X rail and workpiece transform'
    workpiece_axis = transform[:3, :3].T @ direction
    if not on_x(workpiece_axis):
        return None, f'{robot}: E1 is not parallel to workpiece X'
    return bool(workpiece_axis[0] > 0.), None

def encode_action(source_q7, target_q7, prediction, axis_limits,
                  axis_resolution, axis_speeds, *, reverse_e1=False):
    """Only values available before the candidate's physical edge check."""
    q, goal, candidate = (np.asarray(v, dtype=np.float64) for v in
                          (source_q7, target_q7, prediction["q7"]))
    limits = np.asarray(axis_limits, dtype=np.float64)
    radius = 8. * np.asarray(axis_resolution, dtype=np.float64)
    speed = np.asarray(axis_speeds, dtype=np.float64)
    if (q.ndim != 1 or goal.shape != q.shape or candidate.shape != q.shape
            or limits.shape != (len(q), 2) or radius.shape != q.shape
            or speed.shape != q.shape or np.any(radius <= 0.)
            or np.any(speed <= 0.) or np.any(limits[:, 1] <= limits[:, 0])):
        raise ValueError("Action and axis definitions do not agree")
    if reverse_e1:
        q, goal, candidate = q.copy(), goal.copy(), candidate.copy()
        for vector in (q, goal, candidate):
            vector[0] *= -1
        limits = limits.copy()
        limits[0] = -limits[0, ::-1]
    delta = candidate - q
    axes = np.column_stack((
        2. * (q - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.,
        np.arcsinh((goal - q) / radius), delta / radius,
        np.clip((limits[:, 0] - q) / radius, -1., 1.),
        np.clip((limits[:, 1] - q) / radius, -1., 1.),
        np.log1p(np.abs(delta) / speed),
        np.arcsinh((goal - candidate) / radius), np.log1p(radius / speed)))
    planes = prediction["selected_constraint_jacobians"]
    constraints = np.empty((len(planes), CONSTRAINT_DIM), dtype=np.float64)
    edges = np.empty((len(planes), len(q), EDGE_DIM), dtype=np.float64)
    margins = []
    for i, plane in enumerate(planes):
        gradient = np.asarray(plane["gradient"], dtype=np.float64)
        if gradient.shape != q.shape:
            raise ValueError("Contact gradient has the wrong axis count")
        gap, required = float(plane["gap_m"]), float(plane["required_m"])
        if reverse_e1:
            gradient = gradient.copy()
            gradient[0] *= -1
        margin = gap + float(gradient @ delta) - required
        constraints[i] = (np.arcsinh(gap / .001), np.arcsinh(required / .001),
                          np.arcsinh(margin / .001), float(plane["body_shift_m"]) / .001,
                          float(plane["activated_only_by_lookahead"]))
        edges[i] = np.column_stack((np.arcsinh(gradient * radius / .001),
                                    np.arcsinh(gradient * delta / .001),
                                    np.sign(gradient)))
        margins.append(margin)
    globals_ = np.asarray((np.log1p(len(q)), np.log1p(len(planes)),
        np.log1p(np.max(np.abs(goal - q) / speed)),
        np.log1p(np.max(np.abs(goal - candidate) / speed)),
        np.log1p(np.max(np.abs(delta) / speed)),
        np.log1p(np.linalg.norm(delta / radius)),
        np.arcsinh(min(margins) / .001) if margins else 0., float(bool(planes))))
    values = (axes, constraints, edges, globals_)
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError("Non-finite pre-query action features")
    return tuple(v.astype(np.float32) for v in values)


class FeedbackRanker:
    """NumPy inference for exported weights; scores change order, never admission."""
    @classmethod
    def for_station(cls, checkpoint, profile, robot):
        ranker = cls(checkpoint)
        ranker.reverse_e1, ranker.disabled_reason = registered_e1(profile, robot)
        return ranker

    def __init__(self, checkpoint):
        # Numeric-only callers supply features in the checkpoint convention.
        self.reverse_e1 = False
        self.disabled_reason = None
        path = Path(checkpoint)
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            self.weights = {k: data[k].copy() for k in data.files}
        if self.weights.pop("feature_version").item() != FEATURE_VERSION:
            raise ValueError("The model uses a different pre-query feature contract")
        self.hidden = int(self.weights.pop("hidden"))
        self.rounds = int(self.weights.pop("rounds"))
        self.class_logit_shift = float(self.weights.pop("class_logit_shift"))

    def _linear(self, name, x):
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def rank_actions(self, request, source, target, predictions):
        """Shared ordering for connection recovery and local air-path repair."""
        if self.disabled_reason: return list(predictions), None
        slots=[i for i,p in enumerate(predictions)if p['eligible']]
        if not slots:return list(predictions),None
        scored=[]
        for i in slots:
            prediction=predictions[i]
            score=self.predict(dict(source_q7=source,target_q7=target,prediction=prediction,
                axis_limits=request['axis_limits'],axis_resolution=request['axis_resolution'],
                axis_speeds=request['axis_speeds']))
            scored.append(dict(original_index=i,kind=prediction['kind'],q7=prediction['q7'],ordering_score=score['ordering_score']))
        ranked=sorted(scored,key=lambda row:-row['ordering_score']);ordered=list(predictions)
        for slot,row in zip(slots,ranked):ordered[slot]=predictions[row['original_index']]
        return ordered,dict(model_sha256=self.model_sha256,inference_backend='numpy',inference_calls=len(scored),
            eligible_candidate_count=len(slots),original_candidate_count=len(predictions),scores_in_original_order=scored,
            ordered_eligible_original_indices=[row['original_index']for row in ranked],all_candidates_retained=True,
            physical_acceptance_claimed=False)

    def _mlp(self, name, x):
        return self._linear(name + ".2", np.tanh(self._linear(name + ".0", x)))

    def predict(self, features):
        if self.disabled_reason:
            return None
        axes, constraints, edge, global_ = encode_action(**features, reverse_e1=self.reverse_e1)
        a = np.tanh(self._linear("axis_encoder", axes))
        c = np.tanh(self._linear("constraint_encoder", constraints))
        e = np.tanh(self._linear("edge_encoder", edge))
        m, n = len(c), len(a)
        for layer in range(self.rounds):
            if m:
                messages = self._mlp(f"to_axis.{layer}", np.concatenate((
                    np.broadcast_to(c[:, None, :], (m, n, self.hidden)), e), axis=-1))
                incoming = messages.mean(axis=0)
            else:
                incoming = np.zeros_like(a)
            a = np.tanh(a + self._linear(f"axis_update.{layer}", np.concatenate((a, incoming), axis=-1)))
            if m:
                messages = self._mlp(f"to_constraint.{layer}", np.concatenate((
                    np.broadcast_to(a[None, :, :], (m, n, self.hidden)), e), axis=-1))
                c = np.tanh(c + self._linear(f"constraint_update.{layer}",
                    np.concatenate((c, messages.mean(axis=1)), axis=-1)))
        pooled_c = np.concatenate((c.mean(axis=0), c.max(axis=0))) if m else np.zeros(2*self.hidden, np.float32)
        pooled = np.concatenate((a.mean(axis=0), a.max(axis=0), pooled_c, global_))
        logits = self._mlp("head", pooled)
        logits[0] -= self.class_logit_shift
        probabilities = 1. / (1. + np.exp(-np.clip(logits, -40., 40.)))
        return {"edge_valid_probability": float(probabilities[0]),
                "ordering_score": float(probabilities[0]),
                "model_sha256": self.model_sha256,
                "physical_acceptance_claimed": False}
