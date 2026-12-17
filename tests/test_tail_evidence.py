from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import glueplan

BACKEND = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys,'path',[str(BACKEND),*sys.path]):
    from sdk_tail_evidence import check_tail_pairs, _clock_digest
    from shared_route_common_time import fingerprint


class Oracle:
    def __init__(self):
        self.profile = SimpleNamespace(profile_id='profile')
        self.threshold = .007
        self.queries = self.reused = 0
        self.blocked = False

    def __call__(self,a,sa,b,sb):
        self.queries += 1
        if self.blocked:
            return dict(status='conflict',lower_bound_m=.003)
        return dict(status='clear',lower_bound_m=.008)


def sign(clock):
    clock.pop('clock_sha256',None)
    clock['clock_sha256'] = fingerprint(clock)
    return clock


def make_clock(n=5):
    ids = ['A','B','C','D']
    state = dict(q7=[0.]*7,tool_symbol='nozzle',phase='hold',glue_on=False,
                 owner_id='initial',seam_id=None,operation_index=-1)
    rows = [dict(time_s=i*.02, robots={r:deepcopy(state) for r in ids}) for i in range(n)]
    events = [dict(row['robots'][r],robot_id=r,time_s=row['time_s'],event_code='PATH_SAMPLE',
                   sequence=j*n+i) for j,r in enumerate(ids) for i,row in enumerate(rows)]
    return sign(dict(schema='shared_route_master_common_clock/v1',profile_id='profile',robot_ids=ids,
                     rows=rows,original_events=events,original_event_count=len(events),
                     all_original_boundaries_included=True,terminal_holds_included=True,
                     maximum_period_s=.025,maximum_joint_step_rad=.01,maximum_rail_step_m=.004,
                     rail_check=dict(kinematic_shared_rail_constraints_passed=True),
                     assignment_id='plan',Cmax_s=rows[-1]['time_s']))


class TailEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.parent = make_clock()
        self.child = deepcopy(self.parent)
        self.child['assignment_id'] = 'new plan'
        self.pairs = dict(status='pair_schedule_complete',pair_schedule_verified=True,
                          selected_clock_sha256=self.parent['clock_sha256'],
                          selected_pair_result=dict(status='sampled_pair_clear',all_pairs_checked=True,
                               robot_ids=self.parent['robot_ids'],minimum_lower_bound_m=.0071,
                               checked_pairs=30,expected_pairs=30))
        self.oracle = Oracle()
        self.physical = dict(geometry='ABB')
        self.calls = []

    def check(self):
        return check_tail_pairs(self.parent,sign(self.child),self.pairs,self.oracle,
                                source_physical=self.physical,current_physical=dict(geometry='ABB'),
                                on_record=self.calls.append)

    def test_incremental_clock_digest_matches_canonical_hash(self):
        clock = make_clock(513)
        self.assertEqual(_clock_digest(clock),clock['clock_sha256'])

    def test_full_prefix(self):
        result = self.check()
        self.assertEqual(result['inherited_pairs'],30)
        self.assertTrue(result['pair_schedule_verified'])
        self.assertEqual(result['geometry_queries'],0)
        self.assertTrue(result['static_sampling_completion_required'])

    def test_changed_suffix_checks_every_pair(self):
        self.child['rows'][3]['robots']['A']['q7'][2] = .001
        self.child['original_events'][3]['q7'][2] = .001
        result = self.check()
        self.assertEqual((result['prefix_rows'],result['inherited_pairs'],result['fresh_pair_checks']),
                         (3,18,12))
        self.assertEqual(len(self.calls),12)
        self.assertEqual(min(r['time_s'] for r in self.calls),.06)
        self.assertEqual(result['selected_pair_result']['checked_pairs'],30)
        self.assertEqual(result['selected_pair_result']['minimum_lower_bound_m'],.0071)
        self.assertTrue(result['pair_schedule_verified'])

    def test_new_order_and_timestamps(self):
        self.child['original_events'][13]['event_code'] = 'NOZZLE_SELECT'
        self.child['original_events'][15]['sequence'] += 1
        self.assertEqual(self.check()['prefix_rows'],3)
        self.child['rows'][2]['time_s'] -= .001
        self.assertEqual(self.check()['prefix_rows'],2)
        self.child['rows'][1]['robots']['D']['glue_on'] = True
        self.assertEqual(self.check()['prefix_rows'],1)

    def test_shorter_child(self):
        self.child = make_clock(4)
        result = self.check()
        self.assertEqual(result['prefix_rows'],4)
        self.assertEqual(result['selected_pair_result']['checked_pairs'],24)

    def test_stale_clock_and_partial_receipt(self):
        self.pairs['selected_pair_result']['checked_pairs'] -= 1
        with self.assertRaises(ValueError):
            self.check()
        self.pairs['selected_pair_result']['checked_pairs'] += 1
        self.parent['rows'][0]['robots']['C']['q7'][0] += 1
        with self.assertRaises(ValueError):
            self.check()

    def test_stricter_threshold_forces_fresh_pairs(self):
        self.pairs['threshold_m'] = .006
        self.assertEqual(self.check()['fresh_pair_checks'],30)
        self.pairs.pop('threshold_m')
        self.oracle.threshold = .0072
        result = self.check()
        self.assertEqual(result['inherited_pairs'],0)
        self.assertEqual(result['selected_pair_result']['minimum_lower_bound_m'],.008)

    def test_reject_screen_and_physical_mismatch(self):
        self.child['maximum_period_s'] = .1
        with self.assertRaises(ValueError):
            self.check()
        self.child['maximum_period_s'] = .025
        self.physical['geometry'] = 'other'
        with self.assertRaises(ValueError):
            self.check()

    def test_conflict_retains_witness_and_partial_count(self):
        self.child['rows'][2]['robots']['B']['tool_symbol'] = 'other'
        self.oracle.blocked = True
        result = self.check()
        self.assertFalse(result['pair_schedule_verified'])
        checks = result['selected_pair_result']
        self.assertFalse(checks['all_pairs_checked'])
        self.assertEqual(checks['checked_pairs'],13)
        self.assertEqual(checks['expected_pairs'],30)
        self.assertEqual(checks['witness']['time_s'],.04)
