"""Measure unchanged RAPID polylines against the supplied PVC CAD surface."""

import argparse
from pathlib import Path
import sys

from evidence import sha256_file
from worker import read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve() / 'realistic_station_20261104'
    sys.path.insert(0, str(root))
    from geometry import _bvh, _read_obj, fcl
    from kinematics import np
    from planning import densify

    source_path = root / 'source/source_station.json'
    source = read(source_path)
    overlay_path = root.parent / source['assets']['glue_overlay']['path']
    overlay = fcl.CollisionObject(_bvh(*_read_obj(overlay_path)))
    probe_radius_m = 1e-5
    probe = fcl.Sphere(probe_radius_m)
    request = fcl.DistanceRequest()
    records = {}
    all_maxima = []
    for segment in source['segments']:
        samples = densify([n['xyz_m'] for n in segment['nodes']], step=.010)
        gaps = []
        for point in samples:
            obj = fcl.CollisionObject(probe, fcl.Transform(point))
            gap = fcl.distance(overlay, obj, request, fcl.DistanceResult())
            gaps.append(max(0., gap + probe_radius_m))
        maximum = max(gaps)
        all_maxima.append(maximum)
        records[segment['segment_id']] = {'maximum_gap_m': maximum, 'median_gap_m': float(np.median(gaps)),
                                          'sample_count': len(gaps), 'within_3mm': maximum <= .003}
    summary = {'total': len(all_maxima), 'within_3mm': sum(g <= .003 for g in all_maxima),
               'over_3mm_to_10mm': sum(.003 < g <= .010 for g in all_maxima),
               'over_10mm_to_50mm': sum(.010 < g <= .050 for g in all_maxima),
               'over_50mm': sum(g > .050 for g in all_maxima),
               'median_of_seam_maxima_m': float(np.median(all_maxima)), 'max_m': max(all_maxima)}
    save(args.output, {'schema_version': 1, 'source_sha256': sha256_file(source_path),
                       'overlay_sha256': sha256_file(overlay_path), 'position_threshold_m': .003,
                       'sample_step_m': .010, 'summary': summary, 'source_seams': records})
    print(summary)


if __name__ == '__main__':
    main()
