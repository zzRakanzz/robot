"""Source CAD clearance checks for the closed-door station; no dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from math import atan2
from pathlib import Path
import sys
from source_contract import input_backend

CODE_ROOT = Path(__file__).resolve().parent
ROOT = input_backend().parents[1] / 'realistic_station_20261104'
VEHICLE_DIR = ROOT.parent / "assets/car_welding/source_processed"
for dep in (CODE_ROOT / ".deps", CODE_ROOT.parent / ".runtime/car-welding-geometry-deps"):
    sys.path.insert(0, str(dep))

import fcl
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


PRIMARY = ("BASE", *(f"LINK0{i}" for i in range(1, 7)))
AUXILIARY = ("LINKARM", "LINKROD", "BAL-A", "BAL-B")
TOOL = "NOZZLE_F2"
LOGOS = {2: ("LOGO02",), 3: ("LOGO01", "LOGO03"), 4: ("LOGO04", "LOGO05")}
NUMERICAL_GUARD_M = 2e-6

# Revolute attachment neighbours, installed wrist tool, and explicitly identified
# parallelogram/balance assembly attachments. Inter-arm tests exclude nothing.
SELF_EXCLUSIONS = {frozenset((a, b)) for a, b in zip(PRIMARY, PRIMARY[1:])}
SELF_EXCLUSIONS.update(frozenset(pair) for pair in (
    ("LINK06", TOOL),
    ("LINKARM", "LINK01"), ("LINKARM", "LINK02"), ("LINKARM", "LINKROD"),
    ("LINKROD", "LINK03"),
    ("BAL-A", "LINK01"), ("BAL-A", "BAL-B"), ("BAL-B", "LINK02"),
))


@dataclass(frozen=True)
class Clearance:
    distance_m: float
    pair: tuple[str, str] | None
    query_count: int
    capped: bool
    intersecting: bool = False


@dataclass
class _Part:
    name: str
    geometry: object
    lo: np.ndarray
    hi: np.ndarray
    source_vertices: int
    hull_vertices: int
    hull_facets: int
    mesh: tuple[np.ndarray, np.ndarray] | None = None
    surface_model: object | None = None

    def surface(self):
        if self.mesh is None:
            return None
        if self.surface_model is None:
            self.surface_model = _bvh(*self.mesh)
        return self.surface_model


@dataclass(frozen=True)
class _Placed:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    part: _Part
    transform: np.ndarray

    @cached_property
    def obj(self):
        """Create the narrow-phase shape only for a surviving box pair."""
        T = self.transform
        return fcl.CollisionObject(self.part.geometry, fcl.Transform(T[:3,:3].copy(), T[:3,3].copy()))

    def surface_obj(self):
        if self.part is None:
            return None
        model = self.part.surface()
        if model is None:
            return None
        T = self.transform
        return fcl.CollisionObject(model, fcl.Transform(T[:3, :3].copy(), T[:3, 3].copy()))


@dataclass(frozen=True)
class Pose:
    parts: tuple[_Placed, ...]

    @cached_property
    def bounds(self):
        # A restricted/reordered pose created by dataclasses.replace must
        # derive boxes from its own members, never the original full arm.
        if not self.parts:
            return None
        return np.asarray([(p.lo,p.hi) for p in self.parts]).transpose(1,0,2)


@dataclass
class _Bucket:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    face_ids: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    model: object | None = None
    _object: object | None = None

    @property
    def obj(self):
        if self._object is None:
            original = self.faces[self.face_ids]
            vertices, mapped = np.unique(original, return_inverse=True)
            coords = np.ascontiguousarray(self.vertices[vertices], dtype=np.float64)
            faces = np.ascontiguousarray(mapped.reshape(-1, 3), dtype=np.int32)
            self.model = _bvh(coords, faces)
            self._object = fcl.CollisionObject(self.model)
        return self._object


def _bvh(vertices, faces):
    model = fcl.BVHModel()
    model.beginModel(len(faces), len(vertices))
    model.addSubModel(np.ascontiguousarray(vertices, dtype=np.float64),
                      np.ascontiguousarray(faces, dtype=np.int32))
    model.endModel()
    return model


def _read_obj(path):
    coords, tris = [], []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.startswith("v "):
                coords.append([float(value) for value in line.split()[1:4]])
            elif line.startswith("f "):
                indices = [int(token.split("/")[0]) for token in line.split()[1:]]
                indices = [k - 1 if k > 0 else k + len(coords) for k in indices]
                tris.extend((indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1))
    points = np.asarray(coords, dtype=np.float64)
    faces = np.asarray(tris, dtype=np.int32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError(f"invalid CAD vertices in {path}")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.min() < 0 or faces.max() >= len(points):
        raise ValueError(f"invalid CAD faces in {path}")
    return points * .001, faces


def _cad_part(name, paths):
    components = [_read_obj(path) for path in paths]
    coords, faces = [], []
    offset = 0
    for v, f in components:
        coords.append(v)
        faces.append(f + offset)
        offset += len(v)
    points = np.vstack(coords)
    part = _convex(name, points)
    part.mesh = (points, np.vstack(faces))
    return part


def _convex(name, points):
    points = np.ascontiguousarray(points, dtype=np.float64)
    unique = np.unique(points, axis=0)
    hull = ConvexHull(unique)
    facets = hull.simplices.copy()
    normals = np.cross(unique[facets[:, 1]] - unique[facets[:, 0]],
                       unique[facets[:, 2]] - unique[facets[:, 0]])
    reverse = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    facets[reverse] = facets[reverse][:, [0, 2, 1]]
    hull_ids = np.sort(hull.vertices)
    facets = np.searchsorted(hull_ids, facets)
    faces = np.column_stack([np.full(len(facets), 3), facets]).ravel().astype(np.int32)
    hull_points = np.ascontiguousarray(unique[hull_ids])
    geom = fcl.Convex(hull_points, len(facets), faces)
    return _Part(name, geom, points.min(axis=0), points.max(axis=0), len(points), len(hull_ids), len(facets))


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _partition_vehicle(name, vertices, faces, cell_m):
    """Assign each complete triangle to exactly one centroid bucket.

    A bucket's bounds are the extrema of its *original triangle vertices*,
    never the nominal centroid cell, so long triangles crossing cells are retained.
    """
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all() or
            faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu" or
            not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"invalid full source triangle array: {name}")
    floor_lo = np.floor(vertices.min(axis=0) / cell_m).astype(np.int64) - 1
    floor_hi = np.floor(vertices.max(axis=0) / cell_m).astype(np.int64) + 1
    dims = tuple(floor_hi - floor_lo + 1)
    keys = np.empty(len(faces), dtype=np.int64)
    for start in range(0, len(faces), 250_000):
        tris = vertices[faces[start:start + 250_000]]
        ijk = np.floor(tris.astype(np.float64).mean(axis=1) / cell_m).astype(np.int64) - floor_lo
        keys[start:start + len(tris)] = np.ravel_multi_index(ijk.T, dims)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1, len(faces)]
    buckets = []
    for start, end in zip(starts, starts[1:]):
        ids = order[start:end].astype(np.int32)
        tri_points = vertices[faces[ids]].reshape(-1, 3)
        buckets.append(_Bucket(f"{name}:{sorted_keys[start]}", vertices, faces, ids,
                               tri_points.min(axis=0).astype(np.float64),
                               tri_points.max(axis=0).astype(np.float64)))
    if sum(len(b.face_ids) for b in buckets) != len(faces):
        raise RuntimeError(f"partition lost triangles: {name}")
    return tuple(buckets)


def _rigid(rotation, displacement):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = displacement
    return out


def _rotate_y(angle):
    return Rotation.from_rotvec([0., angle, 0.]).as_matrix()


def auxiliary_transforms(chain, config, q2_pivot):
    """Source CAD pins constrain the parallel linkage and balance assemblies."""
    q2, q3 = config[2:4]
    shoulder = np.array([.200, 0., .680])
    rod_prox = np.array([-.100, 0., .680])
    rocker = _rotate_y(q2 + q3)
    rod = _rotate_y(q2)
    rod_prox_moved = shoulder + rocker @ (rod_prox - shoulder)
    bal_prox = np.array([-.47805, .047, .5326])
    bal_dist = np.array([.3217, .047, .7084])
    bal_dist_moved = q2_pivot + rod @ (bal_dist - q2_pivot)
    before, after = bal_dist - bal_prox, bal_dist_moved - bal_prox
    angle = atan2(before[2], before[0]) - atan2(after[2], after[0])
    balance = _rotate_y(angle)
    return (
        chain[1] @ _rigid(rocker, shoulder - rocker @ shoulder),
        chain[1] @ _rigid(rod, rod_prox_moved - rod @ rod_prox),
        chain[1] @ _rigid(balance, bal_prox - balance @ bal_prox),
        chain[1] @ _rigid(balance, bal_dist_moved - balance @ bal_dist),
    )


def _placed(part, transform):
    rot, shift = transform[:3, :3], transform[:3, 3]
    center = rot @ ((part.lo + part.hi) * .5) + shift
    radius = np.abs(rot) @ ((part.hi - part.lo) * .5)
    return _Placed(part.name, center - radius, center + radius, part, transform.copy())


def _lower_gap(a, b):
    return float(np.linalg.norm(np.maximum(0., np.maximum(a.lo - b.hi, b.lo - a.hi))))


def _near_parts(left,right,cap,left_bounds=None,right_bounds=None):
    """Discard only boxes separated on an axis by more than the guarded cap."""
    if not left or not right:return []
    alo,ahi=left_bounds if left_bounds is not None else np.asarray([(p.lo,p.hi)for p in left]).transpose(1,0,2)
    blo,bhi=right_bounds if right_bounds is not None else np.asarray([(p.lo,p.hi)for p in right]).transpose(1,0,2)
    separation=np.maximum(alo[:,None]-bhi,blo-ahi[:,None])
    candidates=np.nonzero(np.all(separation<=cap+NUMERICAL_GUARD_M,axis=2))
    return [(_lower_gap(left[i],right[j]),left[i],right[j]) for i,j in zip(*candidates)]


class StationGeometry:
    """Static full-source body surfaces + enclosing robot/nozzle tessellation hulls."""

    def __init__(self, parts, vehicle, *, cap_m=.05, metadata=None):
        if not np.isfinite(cap_m) or cap_m < .010:
            raise ValueError("clearance cap must be finite and at least 10 mm")
        self.parts = tuple(parts)
        self._centers = np.asarray([(p.lo+p.hi)*.5 for p in self.parts]).reshape(-1,3,1)
        self._radii = np.asarray([(p.hi-p.lo)*.5 for p in self.parts]).reshape(-1,3,1)
        self.vehicle = tuple(vehicle)
        self.cap_m = float(cap_m)
        self.metadata = metadata or {}
        self._lo = np.asarray([b.lo for b in self.vehicle]).reshape(-1, 3)
        self._hi = np.asarray([b.hi for b in self.vehicle]).reshape(-1, 3)
        self._collide_request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)
        self._distance_request = fcl.DistanceRequest(enable_nearest_points=False, enable_signed_distance=False)
        self._self_bounds = {}
        self._part_corners = {}

    @classmethod
    def load(cls, cad_dir=ROOT / "cad", vehicle_dir=VEHICLE_DIR, *, cell_m=.25, cap_m=.05):
        if not np.isfinite(cell_m) or cell_m <= 0:
            raise ValueError("bucket width must be positive")
        cad_dir, vehicle_dir = Path(cad_dir), Path(vehicle_dir)
        parts, buckets = [], []
        metadata = {
            "cad": {}, "vehicle": {}, "cap_m": cap_m, "bucket_cell_m": cell_m,
            "numerical_distance_guard_m": NUMERICAL_GUARD_M,
            "scope": "rigid FCL clearance at queried poses; no calibrated dynamics",
            "robot_shapes": "convex enclosures of STEP-tessellated vertices against vehicle/other arms; may reject concave passages",
            "self_shape_refinement": "convex lower-bound screen, then original STEP triangles for limiting same-arm pairs; signed surface overlap only, not solid containment",
            "vehicle_shapes": "all source NPZ triangles; not a watertight-volume or CAD-surface theorem",
            "self_attachment_exclusions": sorted(sorted(x) for x in SELF_EXCLUSIONS),
            "auxiliary_mapping": "STEP shoulder/parallelogram pins and LINK01–LINK02 balance cylinder pins",
        }
        for name in (*PRIMARY, *AUXILIARY, TOOL):
            logos = LOGOS.get(int(name[-1]), ()) if name in PRIMARY[1:] else ()
            source = [cad_dir / "meshes" / (tag + ".obj") for tag in (name, *logos)]
            part = _cad_part(name, source)
            parts.append(part)
            metadata["cad"][name] = {
                "sources": {p.name: _hash(p) for p in source},
                "source_vertices": part.source_vertices, "hull_vertices": part.hull_vertices,
                "hull_facets": part.hull_facets, "tessellated_facets": len(part.mesh[1]),
            }
        for name in ("frame", "chassis", "doors"):
            path = vehicle_dir / (name + ".npz")
            with np.load(path, allow_pickle=False) as data:
                vertices, faces = data["vertices"], data["faces"]
            group = _partition_vehicle(name, vertices, faces, cell_m)
            buckets.extend(group)
            metadata["vehicle"][name] = {
                "triangle_count": len(faces), "vertex_count": len(vertices),
                "bucket_count": len(group), "npz_sha256": _hash(path),
            }
        return cls(parts, buckets, cap_m=cap_m, metadata=metadata)

    def pose(self, arm, config):
        q = np.asarray(config, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("pose expects E1 metres and six finite joint radians")
        chain = arm.transforms(q)
        if len(chain) != 7:
            raise ValueError("kinematic chain must contain base and six transforms")
        transforms = (*chain, *auxiliary_transforms(chain, q, np.asarray(arm.pivots[1])), chain[-1] @ arm.mount)
        matrices = np.asarray(transforms)
        rotations = matrices[:,:3,:3]
        centers = (rotations @ self._centers)[:,:,0] + matrices[:,:3,3]
        radii = (np.abs(rotations) @ self._radii)[:,:,0]
        lo,hi = centers-radii,centers+radii
        members = tuple(_Placed(part.name,a,b,part,T)
                        for part,a,b,T in zip(self.parts,lo,hi,matrices,strict=True))
        return Pose(members)

    def _narrow_distance(self, a, b):
        if fcl.collide(a, b, self._collide_request, fcl.CollisionResult()):
            return 0.
        return float(fcl.distance(a, b, self._distance_request, fcl.DistanceResult()))

    def _relative_corners(self, a, b):
        # Freeze a and express b's entire CAD box in a's local coordinates.
        corners = self._part_corners.get(b.name)
        if corners is None or corners[0] is not b.part:
            from itertools import product
            corners = b.part, np.array(list(product(*zip(b.part.lo, b.part.hi))))
            self._part_corners[b.name] = corners
        left, right = a.transform, b.transform
        return (corners[1] @ right[:3, :3].T + (right[:3, 3] - left[:3, 3])) @ left[:3, :3]

    def _query(self, queued, initial=None, *, refine_self=False):
        result = initial or Clearance(self.cap_m, None, 0, True)
        best, pair, calls, capped = result.distance_m, result.pair, result.query_count, result.capped
        if result.intersecting:
            return result
        for gap, a, b in sorted(queued, key=lambda row: row[0]):
            if gap > best + NUMERICAL_GUARD_M:
                break
            relative = None
            if refine_self and a.part is not None and b.part is not None:
                anchor = self._self_bounds.get((a.name, b.name))
                if anchor and anchor[0] is a.part and anchor[1] is b.part:
                    margin = anchor[3] - best - 4 * NUMERICAL_GUARD_M
                    if margin > 0:
                        relative = self._relative_corners(a, b)
                        delta = relative - anchor[2]
                        # Every vertex is a convex combination of these corners.
                        if np.max(np.einsum('ij,ij->i', delta, delta)) < margin * margin:
                            continue
            # Collision is authoritative even when unsigned distance is not
            # defined; some FCL backends report a negative overlap sentinel.
            calls += 1
            dist = self._narrow_distance(a.obj, b.obj)
            if not np.isfinite(dist):
                raise RuntimeError(f"FCL produced nonfinite distance for {a.name}/{b.name}")
            if refine_self and dist < best + NUMERICAL_GUARD_M:
                a_surface, b_surface = a.surface_obj(), b.surface_obj()
                if a_surface is not None and b_surface is not None:
                    calls += 1
                    dist = self._narrow_distance(a_surface, b_surface)
                    if not np.isfinite(dist):
                        raise RuntimeError(f"FCL produced nonfinite self-surface distance for {a.name}/{b.name}")
                    if dist > best + 4 * NUMERICAL_GUARD_M:
                        if relative is None:
                            relative = self._relative_corners(a, b)
                        self._self_bounds[a.name, b.name] = (a.part, b.part, relative, dist)
            if dist <= 0:
                return Clearance(0., (a.name, b.name), calls, False, True)
            guarded = max(0., dist - NUMERICAL_GUARD_M)
            if guarded < best:
                best, pair, capped = guarded, (a.name, b.name), False
        return Clearance(best, pair, calls, capped, False)

    def pair_clearance(self, pose_a, pose_b):
        """All links and both nozzles, with no exclusions across robots."""
        return self._query(_near_parts(pose_a.parts,pose_b.parts,self.cap_m,
                                       pose_a.bounds,pose_b.bounds))

    def self_clearance(self, pose, *, cap_m=None):
        """Same-arm non-attachment surface check, optionally with a smaller cap."""
        cap = self.cap_m if cap_m is None else float(cap_m)
        if not np.isfinite(cap) or cap <= 0 or cap > self.cap_m:
            raise ValueError("self clearance cap must be positive and at most the global cap")
        return self._query([(_lower_gap(a, b), a, b)
                            for index, a in enumerate(pose.parts) for b in pose.parts[index + 1:]
                            if frozenset((a.name, b.name)) not in SELF_EXCLUSIONS],
                           initial=Clearance(cap, None, 0, True), refine_self=True)

    def clearance(self, pose, parked=(), self_check=True):
        queued = [pair for p in parked for pair in _near_parts(pose.parts,p.parts,self.cap_m)]
        result = self._query(queued)
        if self_check:
            result = self._query([(_lower_gap(a, b), a, b)
                                  for index, a in enumerate(pose.parts) for b in pose.parts[index + 1:]
                                  if frozenset((a.name, b.name)) not in SELF_EXCLUSIONS],
                                 initial=result, refine_self=True)
        if result.intersecting:
            return result
        vehicle_pairs = []
        for a in pose.parts:
            sep = np.maximum(0., np.maximum(a.lo - self._hi, self._lo - a.hi))
            squared = np.einsum("ij,ij->i", sep, sep)
            for i in np.flatnonzero(squared <= (result.distance_m + NUMERICAL_GUARD_M) ** 2):
                vehicle_pairs.append((float(np.sqrt(squared[i])), a, self.vehicle[i]))
        return self._query(vehicle_pairs, initial=result)

    def pose_clearance(self, arm, config, parked=(), self_check=True):
        return self.clearance(self.pose(arm, config), parked=parked, self_check=self_check)
