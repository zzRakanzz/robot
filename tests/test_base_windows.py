import unittest
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from glueplan.base_windows import base_windows


@dataclass
class Arm:
    base_zero:np.ndarray
    rail_bounds:tuple
    rail_sign:float=1.
    axis_count:int=7
    @property
    def axis_bounds(self):
        return np.array([self.rail_bounds]+[(-3.,3.)]*6)
    def process_point(self,q):
        return self.point_and_jacobian(q)[:3]
    def point_and_jacobian(self,q):
        jac=np.eye(3,7,1)
        jac[0,0]=self.rail_sign
        return jac@q+self.base_zero[:3,3],None,jac,None


@dataclass
class Pose:
    parts:tuple


class Geometry:
    cap_m=.05
    def pose(self,arm,q):
        x=arm.base_zero[0,3]+arm.rail_sign*q[0]
        part=SimpleNamespace(lo=np.array([x-.4,0.,0.]),hi=np.array([x+.4,1.,1.]),name='BASE')
        return Pose((part,))
    def pair_clearance(self,a,b):
        gap=abs(a.parts[0].lo[0]-b.parts[0].lo[0])-.8
        return SimpleNamespace(distance_m=max(0.,gap))


def path(rail):
    return dict(q7=[[x]+[0.]*6 for x in rail],time_s=list(range(len(rail))),
                events=[dict(phase='air',start=0,end=1),
                        dict(phase='glue',start=1,end=3),
                        dict(phase='exit',start=3,end=4)])


class Offset(unittest.TestCase):
    def setUp(self):
        z=np.eye(4)
        other=np.eye(4);other[0,3]=2.
        self.arms={'a':Arm(z,(-2.,0.)),'b':Arm(other,(0.,2.),-1.)}
        self.paths={'a':path([-2.,-.1,-.2,-.3,-2.]),'b':path([0.,1.7,1.8,1.9,0.])}

    def test_uses_world_position_and_all_glue_knots_only(self):
        row,=base_windows(self.paths,self.arms,Geometry())
        self.assertTrue(row['blocked'])
        self.assertAlmostEqual(row['required_offset_m'],.807,places=5)
        self.assertAlmostEqual(row['maximum_offset_m'],.6)
        self.assertAlmostEqual(row['preferred_e1_m']['a'][0],-.709,places=5)
        self.assertAlmostEqual(row['preferred_e1_m']['b'][0],1.291,places=5)
        self.paths['a']['q7'][2][0]=-.8
        row,=base_windows(self.paths,self.arms,Geometry())
        self.assertFalse(row['blocked'])
        self.assertEqual(row['preferred_e1_m'],{})

    def test_other_lanes_and_idle_arms_are_not_restricted(self):
        self.arms['b'].base_zero[1,3]=1.
        self.assertFalse(base_windows(self.paths,self.arms,Geometry()))
        self.arms['b'].base_zero[1,3]=0.
        self.paths['b']['events'][1]['phase']='wait'
        self.assertFalse(base_windows(self.paths,self.arms,Geometry()))

    def test_shift_is_only_installed_after_both_joins_and_whole_clock(self):
        from glueplan.base_windows import relocate_blocked_pair
        from glueplan.fleet_launch import delayed
        from glueplan.fleet_repair import check_peers
        a=path([-1.,-.1,-.1,-.1,-1.])
        b=path([1.,1.9,1.9,1.9,1.])
        for r,p in [('a',a),('b',b)]:
            for e in p['events']:e.update(task=r,tool='tip')
            for j in (1,2,3):p['q7'][j][1]=j*.01
        paths={'a':a,'b':delayed(b,4.)}
        pose=lambda r,q:self.arms[r].base_zero[0,3]+self.arms[r].rail_sign*q[0]
        distance=lambda a,b:max(0.,abs(a-b)-.8)
        fleet=dict(paths=paths,report=check_peers(paths,pose,distance))
        self.assertTrue(fleet['report']['passed'])
        rows=base_windows(paths,self.arms,Geometry())
        def attempt(clearance):
            return relocate_blocked_pair(fleet,rows,{(r,'tip'):a for r,a in self.arms.items()},
                {'a':[[-.09,0.,0.],[-.07,0.,0.]],'b':[[.11,0.,0.],[.13,0.,0.]]},
                lambda *args:1.,lambda *args:True,clearance,pose,distance,1.,.6,limit=4)
        failed,_=attempt(lambda r,t,q:0. if .82<abs(q[0])<.91 or 1.09<q[0]<1.18 else .02)
        self.assertIs(failed,fleet)
        result,trials=attempt(lambda *args:.02)
        self.assertEqual(trials[-1]['stage'],'joint')
        self.assertEqual(result['window_schedule']['full_overlap_s'],2.)
        self.assertEqual(result['report']['makespan_s'],4.)
        self.assertEqual(fleet['report']['makespan_s'],8.)

    def test_unavailable_offset_excluded_by_registered_travel(self):
        self.arms['a'].rail_bounds=(-.6,0.)
        self.paths['a']=path([-.6,-.1,-.2,-.3,-.6])
        rows=base_windows(self.paths,self.arms,Geometry())
        self.assertNotIn('a',rows[0]['preferred_e1_m'])
        self.assertAlmostEqual(rows[0]['preferred_e1_m']['b'][0],1.291,places=5)
