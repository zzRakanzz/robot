from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import glueplan

BACKEND = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(BACKEND), *sys.path]):
    import sdk_retimed_pairs as review
    from shared_route_common_time import fingerprint


def sign(clock):
    clock.pop('clock_sha256', None)
    clock['clock_sha256'] = fingerprint(clock)
    return clock


def make_clock():
    robots = list('ABCD')
    rows, events = [], []
    for i in range(5):
        time = i*.02
        states = {r:dict(q7=[.001*i]+[0.]*6, phase='approach', owner_id='air:'+r,
                         tool_symbol='port', glue_on=False, seam_id='task', operation_index=1)
                  for r in robots}
        rows.append(dict(time_s=time, robots=states))
        for r in robots:
            events.append(dict(deepcopy(states[r]),robot_id=r,time_s=time,sequence=len(events),
                               event_code='PATH_SAMPLE'))
    return sign(dict(schema='shared_route_master_common_clock/v1',profile_id='profile',robot_ids=robots,
                     rows=rows,original_events=events,original_event_count=len(events),
                     all_original_boundaries_included=True,terminal_holds_included=True,
                     maximum_period_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
                     rail_check=dict(kinematic_shared_rail_constraints_passed=True),
                     Cmax_s=rows[-1]['time_s']))


class Oracle:
    def __init__(self):
        self.profile = SimpleNamespace(profile_id='profile', robot_ids=list('ABCD'))
        self.queries = self.reused = 0
        self.results = {}
        self.threshold = .007
        self.block = None
        self.lower = .008

    def __call__(self, a, sa, b, sb):
        self.queries += 1
        self.results[self.queries] = (a,b)
        if self.block == (a,b):
            return dict(status='conflict',lower_bound_m=.002)
        return dict(status='clear',lower_bound_m=self.lower)


class RetimedPairsTest(unittest.TestCase):
    def setUp(self):
        self.parent = make_clock()
        self.child = deepcopy(self.parent)
        self.pairs = dict(status='pair_schedule_complete',pair_schedule_verified=True,
                          selected_clock_sha256=self.parent['clock_sha256'],
                          selected_pair_result=dict(status='sampled_pair_clear',all_pairs_checked=True,
                               robot_ids=list('ABCD'),minimum_lower_bound_m=.0071,
                               checked_pairs=30,expected_pairs=30))
        self.oracle = Oracle()
        self.records = []
        self.source = dict(physical='test')

    def run_check(self):
        return review.check_retimed_pairs(self.parent,sign(self.child),self.pairs,self.oracle,
            source_physical=self.source,current_physical=dict(physical='test'),on_record=self.records.append)

    def test_local_shift_reuses_peers_and_unchanged_later_samples(self):
        for i in (1,2):
            self.child['rows'][i]['robots']['A']['q7'][0] -= .001
            self.child['original_events'][4*i]['q7'][0] -= .001
        receipt = self.run_check()
        self.assertTrue(receipt['pair_schedule_verified'])
        self.assertEqual(receipt['selected_pair_result']['checked_pairs'],30)
        self.assertEqual(receipt['selected_pair_result']['minimum_lower_bound_m'],.0071)
        self.assertEqual(receipt['inherited_pairs'],24)
        self.assertEqual(receipt['fresh_pair_checks'],6)
        self.assertEqual(receipt['geometry_queries'],6)
        self.assertEqual(receipt['pair_query_accounting']['native_calls'],6)
        self.assertEqual({r['time_s'] for r in self.records},{.02,.04})
        for row in receipt['pair_query_accounting']['per_pair_counts']:
            self.assertEqual(row['fresh_pair_checks'],2 if row['robot_a']=='A' else 0)
            self.assertEqual(row['fresh_pair_checks']+row['inherited_pairs'],5)

    def test_two_arms_change_and_new_timestamp(self):
        for r in 'BC':
            self.child['rows'][1]['robots'][r]['tool_symbol'] = 'inclined'
        extra = deepcopy(self.child['rows'][2])
        extra['time_s'] = .05
        self.child['rows'].insert(3, extra)
        result = self.run_check()
        self.assertEqual(result['selected_pair_result']['checked_pairs'],36)
        self.assertEqual(result['inherited_pairs'],25)
        self.assertEqual(result['fresh_pair_checks'],11)
        self.assertEqual(sum(x['time_s']==.05 for x in self.records),6)
        self.assertTrue(all((x['robot_a'],x['robot_b']) != ('A','D') for x in self.records
                            if x['time_s']==.02))

    def test_coincident_controls_and_renumbering(self):
        # Same sampled pose, one coincident control changed on arm C.
        self.child['original_events'][10]['event_code'] = 'WAIT_START'
        for event in self.child['original_events']:
            event['sequence'] += 1
        self.assertEqual(self.run_check()['fresh_pair_checks'],3)
        self.assertTrue(all('C' in (x['robot_a'],x['robot_b']) for x in self.records))

    def test_no_reuse_after_sampling_definition_change(self):
        self.child['maximum_rail_step_m'] = .002
        with patch.object(review,'_CACHE_LIMIT',3):
            result = self.run_check()
        self.assertEqual(result['inherited_pairs'],0)
        self.assertEqual(result['selected_pair_result']['minimum_lower_bound_m'],.008)
        self.assertLessEqual(len(self.oracle.results),3)

    def test_stricter_threshold_and_clearance(self):
        self.pairs['threshold_m'] = .006
        self.assertEqual(self.run_check()['fresh_pair_checks'],30)
        self.pairs.pop('threshold_m')
        self.oracle.threshold = .0072
        self.assertEqual(self.run_check()['fresh_pair_checks'],30)
        self.oracle.lower = .0069
        with self.assertRaises(ValueError):
            self.run_check()

    def test_six_pair_receipt_with_collision_stops_at_witness(self):
        self.child['rows'][1]['robots']['D']['glue_on'] = True
        self.oracle.block = ('B','D')
        receipt = self.run_check()
        self.assertFalse(receipt['pair_schedule_verified'])
        result = receipt['selected_pair_result']
        self.assertEqual(result['status'],'conflict')
        self.assertEqual(result['checked_pairs'],11)
        self.assertEqual(result['expected_pairs'],30)
        self.assertFalse(result['all_pairs_checked'])
        self.assertEqual(result['witness'], self.records[-1])
        self.assertEqual(result['witness']['time_s'],.02)
        self.assertEqual(receipt['fresh_pair_checks'],2)

    def test_receipts_and_unchanged_input(self):
        snapshot = fingerprint([self.pairs,self.parent,self.child])
        result = self.run_check()
        self.assertEqual(result['fresh_pair_checks'],0)
        self.assertEqual(result['inherited_pairs'],30)
        self.assertEqual(snapshot,fingerprint([self.pairs,self.parent,self.child]))
        self.pairs['selected_pair_result']['checked_pairs'] = 29
        with self.assertRaises(ValueError):
            self.run_check()
        self.pairs['selected_pair_result']['checked_pairs'] = 30
        self.parent['rows'][0]['robots']['A']['q7'][0] = 1.
        with self.assertRaises(ValueError):
            self.run_check()

    def test_scene_and_sampling_guard(self):
        self.source['physical'] = 'other'
        with self.assertRaises(ValueError):
            self.run_check()
        self.source['physical'] = 'test'
        self.child['original_events'][0]['time_s'] = .001
        with self.assertRaises(ValueError):
            self.run_check()
        self.child['original_events'][0]['time_s'] = 0.
        self.child['rows'][1]['time_s'] = 0.
        with self.assertRaises(ValueError):
            self.run_check()
