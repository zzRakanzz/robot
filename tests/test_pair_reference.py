"""The network scores a pair independently of stationary robots elsewhere."""
from pathlib import Path
from unittest.mock import patch
import unittest
import sys
import numpy as np
import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(B),*sys.path]):
    from temporal_reservation_policy import TemporalProposalRanker
from glueplan.temporal import pair_reference


class Station:
    def __init__(self, names):
        self.robot_ids=names

    def initial_q7(self,r):
        return [0.]*7

    def to_dict(self):
        return dict(world_from_workpiece_m=np.eye(4),
                    robots={r:dict(source_initial_tool_symbol='tool') for r in self.robot_ids})


class PairReferences(unittest.TestCase):
    def test_reference_attached_to_workpiece(self):
        a,b=np.array([3.,-1.,.4]),np.array([-.2,1.4,.6])
        theta=.82
        c,s=np.cos(theta),np.sin(theta)
        rot=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        d=np.array([9.,1.,6.])
        u=pair_reference(a,b,np.eye(3))
        v=pair_reference(rot@b+d,rot@a+d,rot)
        self.assertAlmostEqual(u['length_scale_m'],v['length_scale_m'])
        np.testing.assert_allclose(rot@u['origin_world_m']+d,v['origin_world_m'])
        with self.assertRaises(ValueError):
            pair_reference(a,a,np.eye(3))

    def test_roster_extension_leaves_pair_score_fixed(self):
        bases={'x':[-1.,-.5,0.],'y':[1.,.4,0.],'z':[19.,10.,-2.],
               'w':[-11.,5.,.5],'extra':[5.,0.,-2.]}
        def describe(r,e):
            q=np.asarray(e['q7'])
            p=np.tile(bases[r],(7,1))+np.column_stack((q,np.arange(7)*.1,np.zeros(7)))
            return dict(q=q,bounds=np.tile([-2.,2.],(7,1)),axis_points_m=p,
                        axis_directions=np.tile([1.,0.,0.],(7,1)),prismatic=np.r_[1.,np.zeros(6)],
                        process_point_m=p[-1]+[0,0,.05],outlet_m=p[-1],
                        spray_axis=np.array([0.,0.,1.]),virtual_extension_m=.05)
        times={'x':[0.,1.],'y':[0.,1.]}
        chains={r:[dict(q7=[.1*t]*7,time_s=t,glue_on=False,phase='air_move',owner_id=r,
                        tool_symbol='tool') for t in ts] for r,ts in times.items()}
        scores=[]
        for count in (2,3,4,5):
            ranker=TemporalProposalRanker(B/'neural_temporal/temporal_ranker.npz',
                       Station(list(bases)[:count]),None)
            ranker.describe=describe
            scores.append(ranker._forecast_pair(chains,times,'x','y',1.3))
            self.assertIs(ranker._normalizer('x','y'),ranker._normalizer('y','x'))
            if count>2:
                self.assertNotEqual(ranker._normalizer('x','y')['length_scale_m'],
                                    ranker._normalizer('x','z')['length_scale_m'])
        self.assertEqual(len(set(scores)),1)

