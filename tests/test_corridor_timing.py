from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest, sys
import glueplan
import numpy as np

B=Path(glueplan.__file__).parent/'_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from generate_remaining_process_modes import corridor_timing


class CorridorTiming(unittest.TestCase):
    def test_station_tcp_speed_controls_duration_and_sampling(self):
        for speed in (.25,.6,1.,1.2):
            planner=SimpleNamespace(air_speed=speed,rail_speed=.35,velocity_limits=np.full(6,3.))
            d=np.array([.02,.1,0,0,0,0,0])
            dt,n=corridor_timing(d,np.full(6,3.),planner)
            self.assertAlmostEqual(dt,.32*1.05/speed)
            self.assertLessEqual(dt/n,.025)
            self.assertGreaterEqual(n,10)

    def test_rail_and_joint_constraints_still_bind(self):
        planner=SimpleNamespace(air_speed=1.,rail_speed=.1,velocity_limits=np.full(6,.25))
        for rail,joint,expected in [(.2,.1,2.),(.01,.75,3.)]:
            dt,n=corridor_timing(np.array([rail,joint,0,0,0,0,0]),np.full(6,.1),planner)
            self.assertAlmostEqual(dt,1.05*expected)
            self.assertLessEqual(rail/n,.004)
            self.assertLessEqual(joint/n,.01)
