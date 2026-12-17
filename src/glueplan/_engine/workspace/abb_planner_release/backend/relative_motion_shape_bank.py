"""Relative motion shapes only; no source poses, planner or feasibility claims."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

SCHEMA = 'relative_motion_shape_bank/v1'
SAMPLE_COUNT = 8
LENGTH_EPSILON_M = 1e-9
LATERAL_EPSILON = 1e-8
CANONICAL_DECIMALS = 12


def xyz(value):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('A finite xyz vector is required')
    return a


def resample_arc(points, count=SAMPLE_COUNT):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('At least two finite xyz points are required')
    lengths = np.linalg.norm(np.diff(p,axis=0),axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    if cumulative[-1] <= LENGTH_EPSILON_M:
        return None
    sampled = []
    for value in np.linspace(0.,cumulative[-1],count):
        i = min(int(np.searchsorted(cumulative,value,side='right')-1),len(lengths)-1)
        while i < len(lengths)-1 and lengths[i] == 0.:i += 1
        if lengths[i] == 0.:sampled.append(p[-1].copy())
        else:sampled.append(p[i]+((value-cumulative[i])/lengths[i])*(p[i+1]-p[i]))
    result = np.asarray(sampled)
    result[0],result[-1] = p[0],p[-1]
    return result


def shape_hash(points):
    raw = json.dumps(np.asarray(points).tolist(),separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def normalize_shape(points):
    sampled = resample_arc(points)
    if sampled is None:return dict(mask=False,reason='zero_arc')
    delta = sampled[-1]-sampled[0]
    length = float(np.linalg.norm(delta))
    if length <= LENGTH_EPSILON_M:return dict(mask=False,reason='zero_endpoint_chord')
    x = delta/length
    relative = (sampled-sampled[0])/length
    lateral = relative-np.outer(relative@x,x)
    distances = np.linalg.norm(lateral,axis=1)
    maximum = float(distances.max())
    if maximum <= LATERAL_EPSILON:
        return dict(mask=False,reason='straight_lateral_frame_undefined',straight_baseline_available=True)
    # Content-based ordered samples break maximum-lateral ties without a world-up.
    index = int(np.flatnonzero(distances >= maximum-1e-12)[0])
    y = lateral[index]-(lateral[index]@x)*x
    y /= np.linalg.norm(y)
    z = np.cross(x,y);z /= np.linalg.norm(z)
    y = np.cross(z,x)
    normalized = np.column_stack((relative@x,relative@y,relative@z))
    normalized[0],normalized[-1] = [0.,0.,0.],[1.,0.,0.]
    normalized = np.round(normalized,CANONICAL_DECIMALS)
    normalized[normalized == 0.] = 0.  # Canonical positive zero for content hashing.
    return dict(mask=True,normalized_points=normalized.tolist(),shape_sha256=shape_hash(normalized))


def straight_baseline(start_m,goal_m):
    start,goal = xyz(start_m),xyz(goal_m)
    points = start+np.linspace(0.,1.,SAMPLE_COUNT)[:,None]*(goal-start)
    points[0],points[-1] = start,goal
    return dict(kind='independent_straight_baseline',points_m=points.tolist(),
                physical_acceptance_claimed=False)


class RelativeMotionShapeBank:
    def __init__(self,path,*,expected_sha256=None):
        raw = Path(path).read_bytes();self.bank_sha256=hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and self.bank_sha256!=expected_sha256:
            raise ValueError('Relative shape bank differs from the declared artifact')
        self.bank=json.loads(raw)
        if self.bank['schema']!=SCHEMA or self.bank['sample_count']!=SAMPLE_COUNT:
            raise ValueError('Incompatible relative shape bank')
        for row in self.bank['prototypes']:
            p=np.asarray(row['normalized_points'],float)
            if (p.shape!=(SAMPLE_COUNT,3)or not np.isfinite(p).all()
                    or not np.array_equal(p[0],[0.,0.,0.])or not np.array_equal(p[-1],[1.,0.,0.])):
                raise ValueError('Invalid normalized prototype')
        self.identity=dict(bank_sha256=self.bank_sha256,schema=SCHEMA,
            recipe_sha256=self.bank['recipe_sha256'],sample_count=SAMPLE_COUNT,
            prototype_count=len(self.bank['prototypes']),not_a_feasibility_model=True)

    def decode(self,start_m,goal_m,*,bend_direction=None,bend_scale_m=None):
        start,goal=xyz(start_m),xyz(goal_m);delta=goal-start
        length=float(np.linalg.norm(delta))
        if length<=LENGTH_EPSILON_M:
            return dict(status='degenerate_endpoint_chord',candidates=[],identity=self.identity)
        if bend_direction is None:
            return dict(status='needs_candidate_bend_direction',candidates=[],identity=self.identity)
        x=delta/length;bend=xyz(bend_direction);y=bend-(bend@x)*x
        size=float(np.linalg.norm(y))
        if size<=LENGTH_EPSILON_M:
            return dict(status='needs_candidate_bend_direction',reason='provided_direction_parallel_or_zero',
                        candidates=[],identity=self.identity)
        if bend_scale_m is None:
            return dict(status='needs_candidate_bend_scale',candidates=[],identity=self.identity)
        scale=float(bend_scale_m)
        if not math.isfinite(scale)or scale<0.:raise ValueError('Explicit finite nonnegative bend scale is required')
        y/=size;z=np.cross(x,y);z/=np.linalg.norm(z);y=np.cross(z,x)
        candidates=[]
        for row in self.bank['prototypes']:
            p=np.asarray(row['normalized_points'],float)
            points=start+length*p[:,0,None]*x+scale*(p[:,1,None]*y+p[:,2,None]*z)
            # The actual caller endpoints are authoritative, not an approximate reconstruction.
            points[0],points[-1]=start,goal
            candidates.append(dict(prototype_id=row['prototype_id'],points_m=points.tolist(),
                direction_and_scale_source='explicit_caller_current_scene',physical_acceptance_claimed=False))
        return dict(status='relative_candidates_decoded',candidates=candidates,identity=self.identity,
            physical_acceptance_claimed=False,all_require_original_whole_and_edge_validation=True)
