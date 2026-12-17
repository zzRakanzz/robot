"""Bind relative style to real station geometry; explicit TRAIN-only control."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
from tool_direction_ranker import (ToolDirectionRanker, FEATURE_VERSION, ARCHITECTURE,
                                   LABEL_VERSION, STYLE_COS_SCALE, STYLE_LOG_RATIO_SCALE)
from tool_preference_ranker import TIP_SCALE_M


def physical_geometry_key(variant):
    """Same float32 physical feature key used by the frozen TRAIN median recipe."""
    tip = np.asarray(variant['physical_tip_tool_m'], dtype=np.float64)
    axis = np.asarray(variant['spray_axis_tool_xyz'], dtype=np.float64)
    if (tip.shape != (3,) or axis.shape != (3,) or not np.isfinite(tip).all()
            or not np.isfinite(axis).all() or not np.linalg.norm(axis) > 0.):
        raise ValueError('Invalid registered physical tool geometry')
    encoded = np.concatenate((tip / TIP_SCALE_M, axis / np.linalg.norm(axis))).astype('<f4')
    return sha256(encoded.tobytes()).hexdigest()


class ConfiguredDirectionModeStrategy:
    def __init__(self, checkpoint, *, scene_manifest, tool_variants, relative_style_baseline=None):
        self.ranker = ToolDirectionRanker(checkpoint)
        scene = json.loads(Path(scene_manifest).read_text('utf-8-sig'))
        bounds = [part['bbox_m'] for part in scene['vehicle'].values()
                  if isinstance(part, dict) and 'bbox_m' in part]
        if not bounds:
            raise ValueError('Current registered vehicle has no geometric bounds')
        self.bounds = [[min(b[0][i] for b in bounds) for i in range(3)],
                       [max(b[1][i] for b in bounds) for i in range(3)]]
        self.variants = {name: {'physical_tip_tool_m': list(value['physical_tip_tool_m']),
                                'spray_axis_tool_xyz': list(value['spray_axis_tool_xyz'])}
                         for name, value in tool_variants.items()}
        geometry = {'vehicle_bounds_m': self.bounds, 'tool_candidates': self.variants}
        geometry_sha = sha256(json.dumps(geometry, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.baseline = None
        baseline_sha = None
        if relative_style_baseline is not None:
            raw = Path(relative_style_baseline).read_bytes()
            baseline = json.loads(raw.decode('utf-8-sig'))
            if (baseline.get('schema') != 'train_relative_strategy_median/v1'
                    or baseline.get('source') != 'TRAIN_only'
                    or baseline.get('paired_model_sha256') != self.ranker.model_sha256
                    or baseline.get('training_dataset_sha256') != self.ranker.training_dataset_sha256
                    or baseline.get('feature_version') != FEATURE_VERSION
                    or baseline.get('label_version') != LABEL_VERSION
                    or baseline.get('target_order') != ['approach.cos', 'approach.log_ratio',
                                                        'retreat.cos', 'retreat.log_ratio']):
                raise ValueError('TRAIN median control does not bind this frozen model and labels')
            self.baseline = baseline['train_median_baseline']
            if self.baseline.get('source') != 'TRAIN_only':
                raise ValueError('Median style control must be computed from TRAIN only')
            for value in [self.baseline['global_median'], *self.baseline['tool_medians'].values()]:
                array = np.asarray(value, dtype=float)
                if (array.shape != (4,) or not np.isfinite(array).all()
                        or not np.all(np.abs(array[[0, 2]]) <= 1.)):
                    raise ValueError('Invalid frozen relative style median')
            baseline_sha = sha256(raw).hexdigest()
        self.identity = {'schema': 'learned_relative_endpoint_strategy/v1',
            'model_sha256': self.ranker.model_sha256,
            'training_dataset_sha256': self.ranker.training_dataset_sha256,
            'feature_version': FEATURE_VERSION, 'architecture': ARCHITECTURE,
            'label_version': LABEL_VERSION, 'station_feature_geometry_sha256': geometry_sha,
            'candidate_policy': 'stable preference/style ordering; all candidates retained',
            'candidate_count': len(self.variants), 'all_candidates_retained': True,
            'relative_style_mode': 'learned_direction' if self.baseline is None else 'TRAIN_physical_tool_median',
            'relative_style_baseline_recipe_sha256': baseline_sha,
            'style_cos_scale': STYLE_COS_SCALE, 'style_log_ratio_scale': STYLE_LOG_RATIO_SCALE,
            'style_semantics': 'relative_intended_TCP_motion_style_not_feasibility',
            'physical_acceptance_claimed': False}
        self.inference_count = 0
        self.inference_wall_s = 0.

    def __call__(self, points_m):
        started = perf_counter()
        answer = self.ranker.rank_tools(points_m, self.bounds, self.variants)
        if self.baseline is not None:
            styles = {}
            for name, variant in self.variants.items():
                value = self.baseline['tool_medians'].get(physical_geometry_key(variant), self.baseline['global_median'])
                styles[name] = dict(approach=dict(cos=float(value[0]), log_ratio=float(value[1])),
                                    retreat=dict(cos=float(value[2]), log_ratio=float(value[3])))
            # Scores/probabilities/order come from exactly the same e5 checkpoint.
            answer = dict(answer, relative_strategy_by_tool=styles)
        self.inference_count += 1
        wall = perf_counter() - started
        self.inference_wall_s += wall
        return dict(answer, identity=self.identity, inference_wall_s=wall)
