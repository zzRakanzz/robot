import importlib.util
from pathlib import Path
import unittest

P=Path(__file__).resolve().parents[1]/'src/glueplan/_engine/workspace/abb_planner_release/backend/sdk_reserved_air.py'
spec=importlib.util.spec_from_file_location('reserved_air',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class ReservedAirTests(unittest.TestCase):
    def test_waits_at_internal_node_when_initial_hold_is_blocked(self):
        result=m.retime_reserved_air_path([0.,1.,2.],[1.,2.],[2.],
            check_motion=lambda node,delay:'clear'if node==0 or delay==2. else'conflict',
            check_hold=lambda node,a,b:'clear'if node==1 else'conflict')
        self.assertEqual(result['status'],'air_retiming_samples_clear')
        self.assertEqual(result['added_node_waits_s'],{1:2.})
        self.assertFalse(result['full_execution_verified'])

    def test_split_waits_can_preserve_the_original_directed_path(self):
        result=m.retime_reserved_air_path([0.,1.,2.],[1.,2.],[2.],
            check_motion=lambda node,delay:'clear'if delay==(1. if node==0 else 2.)else'conflict',
            check_hold=lambda node,a,b:'clear'if(node,a,b)in[(0,0.,1.),(1,1.,2.)]else'conflict')
        self.assertEqual(result['added_node_waits_s'],{1:1.,0:1.})
        self.assertEqual(result['arrival_relative_s'],4.)

    def test_only_checked_goals_are_accepted(self):
        result=m.retime_reserved_air_path([0.,1.],[1.],[2.],
            check_motion=lambda node,delay:'clear',check_hold=lambda node,a,b:'conflict')
        self.assertEqual(result['status'],'no_retiming_on_checked_labels')

    def test_incomplete_geometry_is_not_infeasibility(self):
        result=m.retime_reserved_air_path([0.,1.],[1.],[1.],
            check_motion=lambda node,delay:'pending',check_hold=lambda node,a,b:'clear')
        self.assertEqual(result['status'],'retiming_pending')

    def test_zero_delay_does_not_add_waits(self):
        result=m.retime_reserved_air_path([0.,1.],[],[0.],
            check_motion=lambda node,delay:'clear',check_hold=lambda *args:self.fail('Unexpected hold'))
        self.assertEqual(result['added_node_waits_s'],{})

    def test_bad_times_rejected(self):
        with self.assertRaises(ValueError):m.retime_reserved_air_path([0.,0.],[],[0.],check_motion=None,check_hold=None)


if __name__=='__main__':unittest.main()
