import copy
import math
import unittest

from glueplan.process_policy import (EVIDENCE_DEPENDENCIES, assess_reuse,
    propose_recovery_actions, quaternion_matrix, robotic_scope, tcp_at_standoff,
    validate_gun_transitions, validate_parent_coverage)


class PolicyTests(unittest.TestCase):
    def test_tcp_is_extended_once_and_rounded_quaternion_normalized(self):
        tool = dict(nominal_standoff_m=.050, virtual_extension_axis_sign=1,
                    flange_from_tcp50_translation_m=[0., 0., .55],
                    flange_from_tcp50_quaternion_wxyz=[1., 0., 0., 0.])
        self.assertEqual(tcp_at_standoff(tool, .050)[2][3], .55)
        self.assertAlmostEqual(tcp_at_standoff(tool, .020)[2][3], .52)
        del tool['virtual_extension_axis_sign']
        with self.assertRaises(ValueError):
            tcp_at_standoff(tool, .020)
        self.assertAlmostEqual(quaternion_matrix([.762847, .592517, -.158765, -.204404])[2][2], .2474328406, places=5)

    def test_tcp_change_keeps_physical_queries_but_invalidates_tracking(self):
        old = {key: key + '_same' for keys in EVIDENCE_DEPENDENCIES.values() for key in keys}
        new = copy.deepcopy(old)
        new['process_tcp'] = 'new_source_tooldata'
        result = assess_reuse(old, new)
        self.assertTrue(result['body_self']['reusable'])
        self.assertTrue(result['pair_clock']['reusable'])
        self.assertFalse(result['process_tracking']['reusable'])
        self.assertFalse(result['speed_limits']['reusable'])
        self.assertEqual(result['process_tracking']['changed'], ['process_tcp'])
        self.assertTrue(result['axis_limits']['reusable'])

    def test_denser_sample_or_new_timing_never_inherits_wrong_query(self):
        old = {key: key for keys in EVIDENCE_DEPENDENCIES.values() for key in keys}
        new = dict(old, q_samples='denser')
        self.assertFalse(assess_reuse(old, new)['body_self']['reusable'])
        self.assertFalse(assess_reuse(old, new)['pair_clock']['reusable'])
        new = dict(old, all_robot_q_samples='new_path')
        self.assertFalse(assess_reuse(old, new)['pair_clock']['reusable'])
        new = dict(old, time_samples='retimed')
        self.assertFalse(assess_reuse(old, new)['pair_clock']['reusable'])
        self.assertFalse(assess_reuse({}, {})['body_self']['reusable'])

    def test_only_explicit_iss_is_allocated_and_manual_is_excluded(self):
        self.assertTrue(robotic_scope({'station_class': 'ISS'})['assignable'])
        self.assertFalse(robotic_scope({'station_class': 'UBS'})['assignable'])
        self.assertFalse(robotic_scope({'station_class': 'manual'})['assignable'])
        self.assertFalse(robotic_scope({'colour': 'flat_green'})['assignable'])

    def test_all_nozzles_remain_with_learned_order_and_bounded_distance(self):
        actions = propose_recovery_actions(outlet_symbols=['a', 'b', 'c'], current_outlet='a',
            bottleneck='tool_body_contact', learned_outlet_scores={'a': .2, 'b': .9, 'c': .1},
            failure_progress=[.42], normal_turn_peaks=[.7])
        self.assertEqual(actions[0]['kind'], 'retain_current_mode')
        self.assertEqual([r['outlet_symbol'] for r in actions if r['kind'] == 'select_registered_outlet'], ['b', 'c'])
        changed = [r for r in actions if r['kind'] == 'reduce_process_extension']
        self.assertEqual(len(changed), 9)
        self.assertTrue(all(.020 <= r['standoff_m'] < .050 for r in changed))
        self.assertTrue(all(r['physical_acceptance'] is False for r in actions))
        split = [r for r in actions if r['kind'] == 'split_parent_interval']
        self.assertEqual(len(split), 2)
        self.assertEqual(split[0]['source_intervals'], [[0., .42], [.42, 1.]])
        self.assertTrue(split[0]['gun_off_at_split'])
        with self.assertRaises(ValueError):
            propose_recovery_actions(outlet_symbols=['a'], current_outlet='a',
                bottleneck='wrist_limit', learned_outlet_scores={'unknown': .8})

    def test_air_only_bottleneck_does_not_suggest_process_rewriting(self):
        actions = propose_recovery_actions(outlet_symbols=['a', 'b'], current_outlet='a',
            bottleneck='disconnected_entry', failure_progress=[.4])
        self.assertFalse(any(a['kind'] in ('reduce_process_extension', 'split_parent_interval') for a in actions))

    @staticmethod
    def segment(parent, a, b, start, end):
        return dict(parent_id=parent, source_interval=[a, b], start_s=start, end_s=end,
                    source_curve_sha256='source_' + parent, accepted=True, direction=1)

    def test_split_a_then_b_then_a_covers_each_original_once(self):
        rows = [self.segment('a', 0., .4, 0., 4.), self.segment('b', 0., 1., 5., 7.),
                self.segment('a', .4, 1., 8., 14.)]
        result = validate_parent_coverage(rows, {'a': 'source_a', 'b': 'source_b'})
        self.assertEqual(result['parent_count'], 2)
        self.assertEqual(result['segment_count'], 3)

    def test_gap_overlap_wrong_curve_and_reversed_order_are_rejected(self):
        base = [self.segment('a', 0., .4, 0., 4.), self.segment('a', .4, 1., 5., 9.)]
        for edit in ('gap', 'overlap', 'source', 'order', 'unaccepted', 'direction'):
            rows = copy.deepcopy(base)
            if edit == 'gap': rows[1]['source_interval'][0] = .41
            if edit == 'overlap': rows[1]['source_interval'][0] = .39
            if edit == 'source': rows[1]['source_curve_sha256'] = 'changed'
            if edit == 'order': rows[1].update(start_s=1., end_s=3.)
            if edit == 'unaccepted': rows[1]['accepted'] = False
            if edit == 'direction': rows[1]['direction'] = -1
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_parent_coverage(rows, {'a': 'source_a'})

    def test_gun_off_before_port_switch_same_step_order_is_explicit(self):
        events = [dict(robot_id='r', time_s=0., sequence=0, event_code='DISPENSE_ON'),
                  dict(robot_id='r', time_s=1., sequence=1, event_code='DISPENSE_OFF'),
                  dict(robot_id='r', time_s=1., sequence=2, event_code='PORT_SELECT'),
                  dict(robot_id='r', time_s=1., sequence=3, event_code='AIR_MOVE_START')]
        self.assertTrue(validate_gun_transitions(events)['final_guns_off'])
        bad = copy.deepcopy(events)
        bad[1]['event_code'] = 'TCP_DISTANCE_SELECT'
        with self.assertRaises(ValueError): validate_gun_transitions(bad)
        with self.assertRaises(ValueError): validate_gun_transitions(events[:1])
        bad = copy.deepcopy(events)
        bad[2]['sequence'] = 1
        with self.assertRaises(ValueError): validate_gun_transitions(bad)


if __name__ == '__main__':
    unittest.main()
