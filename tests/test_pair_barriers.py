from pathlib import Path
from unittest.mock import patch
import sys
import unittest
import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from process_overlap_seeds import trace_pair_barriers


class PairBarrierTest(unittest.TestCase):
    def test_isolated_process_cell_needs_two_repairs(self):
        axis = [None, None, 'mode#1', None, None]
        grid = [[int(max(abs(i-2),abs(j-2)) != 1) for j in range(5)] for i in range(5)]
        # Neither flank has a free connection, even if one arm may wait.
        result = trace_pair_barriers(grid, axis, axis)
        pair, = result['pairs']
        self.assertEqual(pair['connected'], 0)
        self.assertEqual(pair['clear'], 1)
        self.assertEqual(pair['action'], 'repair_motion')
        self.assertEqual(pair['blocked_samples'], 2)
        self.assertEqual(pair['prefix_blockers'], [[1,1]])
        self.assertEqual(pair['suffix_blockers'], [[3,3]])
        self.assertFalse(result['excludes_whole_task'])
        self.assertFalse(result['joint_verified'])

    def test_one_way_enclosure(self):
        axis = [None, 'on', None, None]
        grid = [[int(i != 2) for j in range(4)] for i in range(4)]
        pair, = trace_pair_barriers(grid, axis, axis)['pairs']
        self.assertEqual(pair['prefix_blockers'], [])
        self.assertEqual(len(pair['suffix_blockers']), 1)

    def test_branch_requiring_wait_and_blocked_other_mode(self):
        grid = [[1,1,0,0], [0,0,1,0], [0,0,0,1]]
        result = trace_pair_barriers(grid, [None, 'A', None], [None, 'X', 'Y', None])
        x, y = result['pairs']
        self.assertEqual(x['action'], 'search_process_pose')
        self.assertEqual(y['action'], 'test_timing')
        self.assertEqual(y['connected'], 1)
        self.assertEqual(y['anchor'], [1,2])
        self.assertEqual(y['blocked_samples'], 0)
        self.assertFalse(result['joint_verified'])

    def test_idle_and_invalid(self):
        self.assertEqual(trace_pair_barriers([[1]], [None], ['run'])['pairs'], [])
        for grid in ([], [[1,1]], [[1],[0,1]]):
            with self.assertRaises(ValueError):
                trace_pair_barriers(grid, [None], ['run'])

