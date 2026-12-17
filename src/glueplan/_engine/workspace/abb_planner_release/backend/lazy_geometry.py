"""Exact vehicle BVH cache with bounded retention.

Source arrays, centroid triangle partitions, bounds, convex robot parts and
narrow-phase queries are unchanged.
Only retained FCL bucket models are evicted and rebuilt on demand.
"""

from collections import OrderedDict

from geometry import StationGeometry, _Bucket


class BucketModelCache:
    """Retain at most the budget, except for a single oversized exact bucket."""

    def __init__(self, *, max_triangles=300_000, max_buckets=12):
        if type(max_triangles) is not int or max_triangles < 1 or type(max_buckets) is not int or max_buckets < 1:
            raise ValueError('Positive integer BVH cache limits are required.')
        self.max_triangles, self.max_buckets = max_triangles, max_buckets
        self.resident = OrderedDict()
        self.triangles = self.hits = self.misses = self.evictions = 0
        self.peak_triangles = self.peak_buckets = 0

    def acquire(self, bucket):
        key = bucket.name
        if key in self.resident:
            self.hits += 1
            self.resident.move_to_end(key)
            return bucket._object
        self.misses += 1
        needed = len(bucket.face_ids)
        while self.resident and (self.triangles + needed > self.max_triangles
                                 or len(self.resident) >= self.max_buckets):
            _, old = self.resident.popitem(last=False)
            self.triangles -= len(old.face_ids)
            old._object = None
            old.model = None
            self.evictions += 1
        obj = _Bucket.obj.fget(bucket)
        self.resident[key] = bucket
        self.triangles += needed
        self.peak_triangles = max(self.peak_triangles, self.triangles)
        self.peak_buckets = max(self.peak_buckets, len(self.resident))
        return obj

    def clear(self):
        for bucket in self.resident.values():
            bucket._object = None
            bucket.model = None
        self.resident.clear()
        self.triangles = 0

    def diagnostics(self):
        return {'retention_only': True, 'max_resident_triangles': self.max_triangles,
                'max_resident_buckets': self.max_buckets, 'resident_triangles': self.triangles,
                'resident_buckets': len(self.resident), 'peak_resident_triangles': self.peak_triangles,
                'peak_resident_buckets': self.peak_buckets, 'cache_hits': self.hits,
                'cache_misses': self.misses, 'evictions': self.evictions,
                'oversized_single_bucket_permitted': True}


class _BoundedBucket(_Bucket):
    def __init__(self, original, cache):
        super().__init__(original.name, original.vertices, original.faces, original.face_ids,
                         original.lo, original.hi)
        self.cache = cache

    @property
    def obj(self):
        return self.cache.acquire(self)


class LazyStationGeometry(StationGeometry):
    """Exact original geometry and query code with a bounded vehicle model LRU."""

    @classmethod
    def from_geometry(cls, geometry, *, max_triangles=300_000, max_buckets=12):
        cache = BucketModelCache(max_triangles=max_triangles, max_buckets=max_buckets)
        result = cls(geometry.parts, [_BoundedBucket(b, cache) for b in geometry.vehicle],
                     cap_m=geometry.cap_m, metadata=geometry.metadata)
        result.bucket_cache = cache
        return result

    @classmethod
    def load(cls, *args, max_triangles=300_000, max_buckets=12, **kwargs):
        original = StationGeometry.load(*args, **kwargs)
        return cls.from_geometry(original, max_triangles=max_triangles, max_buckets=max_buckets)


def make_motion_planner():
    """Use the original planner methods with bounded exact-body BVH retention.

    Initialization mirrors MotionPlanner.__init__ without changing its module
    globals, search methods, source data, overlay or hashed certificate inputs.
    """
    from geometry import _bvh, _read_obj, fcl
    from kinematics import ROOT, load_arm
    from motion import MotionPlanner
    from search_modes import load
    from source_contract import configure_arm, configure_parks, effective_source

    planner = MotionPlanner.__new__(MotionPlanner)
    planner.source = effective_source(load('source/source_station.json'))
    planner.cfg = load('station_config.json')
    portal_file = ROOT / 'source/window_portals.json'
    planner.portals = load('source/window_portals.json')['portals'] if portal_file.is_file() else []
    planner.parks = load('station/park_config.json') if (ROOT/'station/park_config.json').is_file() else {}
    planner.parks = planner.parks.get('robots', planner.parks)
    planner.parks = configure_parks(planner.parks)
    planner.geometry = LazyStationGeometry.load()
    planner.parked = {r: planner.geometry.pose(configure_arm(load_arm(r), r), p['q']) for r, p in planner.parks.items()}
    overlay = planner.source['assets'].get('glue_overlay')
    planner.overlay = fcl.CollisionObject(_bvh(*_read_obj(ROOT.parent / overlay['path']))) if overlay else None
    planner.sphere = fcl.Sphere(1e-5)
    planner.distance_request = fcl.DistanceRequest()
    return planner
