import unittest
from unittest.mock import patch
import numpy as np
from glueplan.loop_exchange import _swept_boxes, _compatible_offsets
from glueplan.reservation_blocks import _fronts, _proposals, align_reservations
from glueplan.fleet_export import execution_summary, transitions


class RelativeLaunchWindows(unittest.TestCase):
    @staticmethod
    def bounds(x):
        pts = np.asarray([[x, 0., .1], [x + .3, 0., .1]])
        return pts - .02, pts + .02

    def test_exact_masks_with_parked_arms_and_unequal_clocks(self):
        rng = np.random.default_rng(217)
        calls = []
        def distance(x, y):
            calls.append((x, y))
            return min(abs(x-y+k) for k in (-.3, 0., .3)) - .04

        for na, nb in ((2, 13), (3, 3), (27, 8), (14, 35)):
            for _ in range(30):
                a, b = rng.normal(size=na), rng.normal(size=nb)
                full = _compatible_offsets(a, b, 4, 7, distance, None, None)
                test = _compatible_offsets(a, b, 4, 7, distance,
                                           _swept_boxes(a, self.bounds), _swept_boxes(b, self.bounds))
                self.assertEqual(test, full)
        calls.clear()
        a, b = [0., .06], [2., 2.2, 2.4]
        self.assertEqual(_compatible_offsets(a, b, 1, 2, distance,
                         _swept_boxes(a, self.bounds), _swept_boxes(b, self.bounds)), 15)
        self.assertFalse(calls)

    def test_arm_parked_after_return_must_remain_in_the_clock(self):
        a, b = [4., .3], [8., 8., 0., 8.]
        mask = _compatible_offsets(a, b, 0, 0, lambda x, y: abs(x-y-.3),
                                   _swept_boxes(a, self.bounds), _swept_boxes(b, self.bounds))
        self.assertEqual(mask, 0)


def path(arm, spans):
    t, axes, events = [0.], [[0.]*7], []
    for phase, duration in spans:
        t.append(t[-1]+duration)
        axes.append([axes[-1][0] + (phase!='wait')] + [0.]*6)
        events.append(dict(phase=phase, start=t[-2], end=t[-1], tool='T',
                           task=arm if phase=='glue' else None))
    return dict(time_s=t, q7=axes, events=events)


class AfterReorder(unittest.TestCase):
    def setUp(self):
        paths={'one':path('a',[('wait',1.),('glue',1.),('wait',2.),('air',1.)]),
               'two':path('b',[('air',2.),('glue',1.),('air',2.)])}
        self.data=dict(paths=paths,pending=[],report=dict(passed=True,makespan_s=5.),
                       reservation_moves=[{'arm':'two'}],
                       visit_order=dict(starts_s={'one':1.,'two':0.},previous_s=9.,full_s=0.))

    def test_peak_order_includes_other_arms_and_preserves_all_candidates(self):
        moves=[dict(arm='a',bounds=(0,2,5,None),offset=x,saved=0.,gain=g)
               for x,g in [(1.,8.),(1.1,10.),(1.2,9.),(1.3,9.),(2.,9.2),(-.5,3.)]]
        moves.append(dict(moves[0], arm='b', gain=1.))
        layers=list(_fronts(moves))
        self.assertEqual([m['offset'] for m in layers[0]], [1.1,-.5,1.])
        self.assertEqual(layers[0][-1]['arm'],'b')
        self.assertCountEqual([id(m) for row in layers for m in row], [id(m) for m in moves])

    def test_temporal_score_changes_order_only_for_the_witness_arm(self):
        a=dict(arm='one',bounds=(0.,1.,2.,4.),offset=.8,saved=0.,gain=1.)
        b=dict(a,offset=-.2,gain=.6)
        def score(paths,pair,t):
            self.assertEqual(pair,('one','two'))
            self.assertEqual(t,1.3)
            return .99 if paths['one']['time_s'][1] > 1. else .01
        with patch('glueplan.reservation_blocks._options',
                   side_effect=lambda paths,r:[a,b] if r=='one' else []):
            p=self.data['paths']
            self.assertEqual(list(_proposals(p,score,{},after_visit=True)),[a,b])
            hit={'one':(('one','two'),1.3)}
            self.assertEqual(list(_proposals(p,score,hit,after_visit=True)),[b,a])

    def test_only_wait_changes_and_prior_stage_remains_traceable(self):
        f=self.data
        res=align_reservations(f,lambda r,q:q[0],lambda a,b:.05,limit=6,after_visit=True)
        self.assertEqual(res['reservation_moves'],f['reservation_moves'])
        note=res['visit_order']
        self.assertEqual(note['initial_offsets_s'],{'one':1.,'two':0.})
        self.assertEqual(note['starts_s'],{'one':2.,'two':0.})
        self.assertEqual(note['saved_s'],4.)
        self.assertEqual(note['full_s'],1.)
        self.assertEqual(res['execution_metrics'],execution_summary(res['paths'])['execution_metrics'])
        self.assertEqual(f['visit_order']['full_s'],0.)
        for r,p in res['paths'].items():
            self.assertEqual(p['q7'],f['paths'][r]['q7'])
            flags=[e['event_code'] for e in transitions(r,p,'T')]
            for event in ['DISPENSE_ON','DISPENSE_START','DISPENSE_END','DISPENSE_OFF','TASK_COMPLETE']:
                self.assertEqual(flags.count(event),1)

    def test_failed_dense_review_keeps_reordered_clock(self):
        with patch('glueplan.reservation_blocks.check_peers',return_value={'passed':False}):
            result=align_reservations(self.data,lambda r,q:q[0],lambda a,b:.05,
                                      limit=6,after_visit=True)
            self.assertIs(result,self.data)
