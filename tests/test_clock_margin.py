from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys

import numpy as np
import glueplan
from glueplan.clock_margin import propose_time_map, smooth, derivative, edge_bound, retime
from glueplan.clock_margin import balance_rail_transfer
from glueplan.clock_margin import repair_rail_excursion

backend = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(backend), *sys.path]):
    from sdk_joint_air_clock import encode_joint_air_time_map
    from shared_route_common_time import _state
    from compose_current_execution import compose_execution
    from test_joint_air_clock import fixture


def make_arm(n=2, sign=1., radius=0.4):
    return SimpleNamespace(rail_sign=sign, pivots=np.zeros((n,3)), base_zero=np.eye(4),
        axes=np.tile([0.,0.,1.], (n,1)), virtual_extension_m=.05,
        physical_tip=np.array([radius-.05,0.,0.]), spray_axis=np.array([1.,0.,0.]), mount=np.eye(4))


class BalancedRailTest(TestCase):
    def repair(self, check, **kw):
        q=np.array([[v,0.] for v in [0.,1.,0.,2.,0.]])
        return repair_rail_excursion(q,np.arange(5.)*3,[0]*5,{0:make_arm(1)},1.,(0.,2.),
                                     check,fractions=[1.],**kw)

    def test_preserve_failed_node_then_try_larger_free_excursion(self):
        calls=[]
        def check(q,i,j):
            calls.append((i,j))
            if len(calls)==1:return False,1
            return True,None
        result=self.repair(check)
        self.assertEqual(calls,[(0,4),(1,4)])
        self.assertEqual(result['axes'][1,0],1.)
        self.assertEqual(result['pinned'],[0,1,4])
        self.assertFalse(result['joint_verified'] or result['accepted'])

    def test_fixed_anchor_and_fallback_to_other_pocket(self):
        r=self.repair(lambda q,i,j:(i==0,None),pinned=[2])
        self.assertEqual((r['start'],r['end'],r['checks']),(0,2,2))
        self.assertEqual(r['saved_m'],2.)
        np.testing.assert_array_equal(r['axes'][:,0],[0.,0.,0.,2.,0.])

    def test_budget_and_bad_feedback(self):
        self.assertIsNone(self.repair(lambda q,i,j:(False,2),budget=1))
        with self.assertRaises(ValueError):self.repair(lambda q,i,j:(False,7))
        with self.assertRaises(ValueError):self.repair(lambda q,i,j:(True,None),pinned=[-1])

    def test_air_travel_conserved_endpoints(self):
        arm=make_arm(n=3,sign=-1.)
        q=np.array([[v,0.,0.,0.] for v in [0.,.2,.5,.3,.8]])
        original=q.copy()
        got=list(balance_rail_transfer(q,np.arange(5.),[0]*5,{0:arm},1.,[0.,1.],fractions=[.5,1.]))
        np.testing.assert_array_equal(q,original)
        np.testing.assert_allclose([x['saved_m'] for x in got],[.4,.2])
        for trial in got:
            self.assertFalse(trial['accepted'] or trial['joint_verified'])
            np.testing.assert_array_equal(trial['rail'][[0,-1]],q[[0,-1],0])
            self.assertTrue(np.all(abs(np.diff(trial['rail']))<=abs(np.diff(q[:,0]))+1.e-12))

    def test_rail_motion_needed_for_tcp_speed(self):
        # An arm rotating near pi/2 must translate to offset tool motion.
        q=np.array([[0.,np.pi/2],[.04,np.pi/2+.1],[0.,np.pi/2+.1]])
        items=list(balance_rail_transfer(q,[0.,.02,.2],[0]*3,{0:make_arm(n=1)},1.,[-1.,1.]))
        self.assertEqual(items,[])

    def test_clock_and_bounds(self):
        q=[[.1,0.],[.4,0.],[.1,0.]]
        for times,bounds in [([0.,0.,1.],[-1,1]),([0.,1.,2.],[0.,.3])]:
            with self.assertRaises(ValueError):
                list(balance_rail_transfer(q,times,[0]*3,{0:make_arm(1)},1.,bounds))


def setup(count):
    components, profile, execution=fixture(count)
    c=execution['common_clock']
    chains=execution['native_request']['assignment']['robot_chains']
    times=sorted({e['time_s'] for e in c['original_events']}|set(np.arange(0.,c['Cmax_s'],.025)))
    c['rows']=[dict(time_s=t,robots={r:_state(x['original_clock_nodes'],t)
        for r,x in chains.items()})for t in times]
    limits={r:dict(axis_speeds=[.8,1.,1.], air_m_s=1., dispense_m_s=.6)for r in chains}
    return components, profile, execution, limits


class ClockTests(TestCase):
    def test_rebuild_multiple_fleets(self):
        for n in (1,2,4,6):
            c,p,e,limits=setup(n)
            tm=propose_time_map(e['common_clock'],lambda r,s:make_arm(),limits,switch_guard=0.)
            self.assertLess(tm['proposed_Cmax_s'],tm['original_Cmax_s'])
            self.assertFalse(tm['accepted'])
            v=encode_joint_air_time_map(c,e,tm)
            self.assertFalse(v['joint_verified'])
            rebuilt=compose_execution(v['components'],[],p,start_delays_s=v['start_delays_s'],
                air_node_waits_s=v['air_node_waits_s'],events_only=True)
            self.assertAlmostEqual(rebuilt['Cmax_s'],tm['proposed_Cmax_s'])
            for r,chain in rebuilt['command_chains'].items():
                src=e['native_request']['assignment']['robot_chains'][r]['original_clock_nodes']
                for t,u in zip(tm['source_times_s'],tm['mapped_times_s']):
                    np.testing.assert_allclose(_state(src,t)['q7'],_state(chain['original_clock_nodes'],u)['q7'],atol=1.e-8)
                def lengths(nodes):
                    return sum((y['time_s']-x['time_s'])for x,y in zip(nodes,nodes[1:])if x['glue_on'])
                self.assertAlmostEqual(lengths(src),lengths(chain['original_clock_nodes']))

    def test_inverse_rail_and_different_arm_sizes(self):
        for n in (1,4,6,7):
            for direction in (-1,1):
                arm=make_arm(n,direction,1.)
                q=np.zeros((1,n+1));delta=q.copy()
                q[:,1]=np.pi/2;delta[:,0]=1.;delta[:,1]=1.
                v=derivative(arm,q,delta,0)[0]
                self.assertAlmostEqual(v,abs(1.-direction))
                self.assertGreaterEqual(edge_bound(arm,q,q+delta)[0],v-1.e-10)

    def test_unavoidable_slowdown(self):
        t=np.arange(0.,5.)
        out,_=smooth(t,np.array([.7,1.1,.7,.7]),np.zeros(4,bool))
        self.assertGreater(out[2]-out[1],1.1)
        with self.assertRaises(ValueError):
            smooth(t,np.array([.7,1.1,.7,.7]),np.ones(4,bool))

    def test_motion_limited_by_slower_peer(self):
        t=np.arange(5.)
        def solve(speed):
            robots=['a','b']
            def allr(x):return {r:x for r in robots}
            return retime(t,allr(np.column_stack([t,np.zeros((5,2))])),allr(np.zeros(5,int)),
                allr(np.zeros(5,bool)),allr({0:make_arm()}),{'a':[2.]*3,'b':[speed]*3},
                allr(2.),allr(.6),[])[0][-1]
        self.assertLess(solve(2.),solve(1.))
        self.assertEqual(solve(1.),4.)

    def test_protected_switch(self):
        out,_=smooth(np.arange(5.),np.ones(4)*.2,np.zeros(4,bool),no_acceleration=np.array([0,1,0,0],bool))
        self.assertEqual(out[2]-out[1],1.)

    def test_missing_arm_or_knot(self):
        c,p,e,limits=setup(2)
        clock=e['common_clock']
        stamp=next(x['time_s'] for x in clock['original_events'] if 0<x['time_s']<clock['Cmax_s'])
        clock['rows']=[x for x in clock['rows'] if x['time_s']!=stamp]
        with self.assertRaises(ValueError):
            propose_time_map(clock,lambda r,s:make_arm(),limits)
        with self.assertRaises(ValueError):
            propose_time_map(clock,lambda r,s:make_arm(),{})

    def test_adjacent_representable_times(self):
        t=np.array([0.,1.,2.,np.nextafter(2.,np.inf),3.,4.])
        out,_=smooth(t,np.diff(t)*.5,np.zeros(5,bool))
        self.assertTrue(np.all(np.diff(out)>0))

