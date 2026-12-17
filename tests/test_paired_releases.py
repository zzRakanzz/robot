"""Release translation and mixed wait reservations on a different arm namespace."""
from unittest import TestCase
from unittest.mock import patch
from time import perf_counter
import sys
import numpy as np
from test_exchange_search import B,W,setup,PointOracle
with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
    from sdk_paired_releases import paired_releases,overlap_curve,joint_release_hints
    from sdk_exchange_search import _concurrency,_order_events
    from sdk_slack_overlap import _intersect
    from sdk_exchange_runtime import rank_exchange_hints
    from compose_current_execution import compose_execution

class ReleaseTests(TestCase):
    def test_curve_signed_offsets_against_independent_intersections(self):
        fixed=[(0.,2.),(3.,3.6),(4.5,6.)]
        mobile=[(.2,1.3),(2.,3.),(3.1,4.3)]
        d=np.r_[np.linspace(-7.,7.,113),-2.,-.2,0.,1.8]
        expected=[sum(b-a for a,b in _intersect(fixed,[(l+t,h+t)for l,h in mobile])) for t in d]
        np.testing.assert_allclose(overlap_curve(fixed,mobile,d),expected,atol=1.e-12)
        self.assertTrue((overlap_curve([],mobile,d)==0).all())

    def test_start_order_and_precedence(self):
        pair=(('a','b'),('c','d'))
        spans={r:[(3.,4.)] if r in 'ab' else [(1.,2.)]for r in 'abcd'}
        ends=dict.fromkeys(spans,5.)
        def plans(**kw):
            return paired_releases(spans,ends,pair,([0.],[0.]),bound_s=7.,step_s=.125,
                                   min_all_s=1.,min_two_s=1.,**kw)
        p,=plans()
        self.assertEqual(p['start_delays_s'],dict(a=0.,b=0.,c=2.,d=2.))
        self.assertFalse(p['accepted'] or p['joint_verified'])
        self.assertFalse(plans(precedences=[('s','e')],task_windows={'s':('a',3.,4.),'e':('d',1.,2.)}))
        with self.assertRaises(ValueError):
            paired_releases(spans,ends,(('a','b'),('c','a')),([0.],[0.]),bound_s=8.,step_s=.125,min_all_s=0.)
    def test_joint_release_budget_and_clock(self):
        with patch.object(sys,'path',[str(B),str(W/'realistic_station_20261104'),*sys.path]):
            c,_,profile,_,_=setup()
            ref=dict(pair_start_delays_s={'A':0.,'B':0.},air_node_waits_s={'C':{'hold':{1:2.}}},
                     start_delays_s=dict.fromkeys(c['robot_chains'],0.),predicted_Cmax_s=9.,
                     predicted_all_robot_processing_s=.01,concurrency_s={2:.01})
            _,report=joint_release_hints(c,profile,ref,PointOracle(),deadline_s=perf_counter()-1)
            self.assertTrue(report['stopped_by_deadline'])
            options,info=joint_release_hints(c,profile,ref,PointOracle(),deadline_s=perf_counter()+10,keep=2)
            self.assertTrue(options)
            self.assertGreater(info['probes'],0)
            class Ranker:
                def order_release_hints(self,components,hints,waits,**kw):
                    return hints[::-1]
            ranked=rank_exchange_hints(c,profile,options,Ranker(),'parent',9.)
            self.assertTrue(all(h['air_node_waits_s']=={} for h in ranked))
            for p in options:
                raw=compose_execution(c,[],profile,events_only=True,start_delays_s=p['start_delays_s'])
                s,e,_,_=_order_events(raw)
                self.assertAlmostEqual(max(e.values()),p['predicted_Cmax_s'])
                self.assertAlmostEqual(_concurrency(s,{}).get(4),p['predicted_all_robot_processing_s'])
            self.assertTrue(ref['air_node_waits_s'])

