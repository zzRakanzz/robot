"""Use a point-distance oracle to exercise paired hints through the real scheduler."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    from compose_current_execution import compose_execution
    from schedule_current_execution import schedule_execution
    from sdk_paired_windows import paired_windows
    from shared_rail_station_profile import SharedRailStationProfile


class PointOracle:
    def __init__(self):
        self.results = {}
        self.queries = self.reused = 0

    def __call__(self, a, x, b, y):
        self.queries += 1
        distance = abs(x['q7'][0] - y['q7'][0])
        return dict(status='conflict' if distance < .007 else 'clear', lower_bound_m=distance)


def scenario(crossing, forecasts):
    # Initially A dispenses [3,4] and [8,10]. Aligning the earlier interval
    # to [1,2] trades 2 s of initial delay for a gun-off hold in [6,8].
    def q(x):
        return [x] + [0.] * 6

    def path(x, y, seconds):
        return dict(q7=[q(x), q(y)], time_s=[0., seconds], tool_symbol='port0')

    routes = dict(A=(-.02, 0.), B=(.20, -.04 if crossing else .04), C=(.5, .4), D=(.7, .6))
    robots, chains, exits = {}, {}, []
    for r, (x, y) in routes.items():
        robots[r] = dict(initial_q7=q(x), source_initial_tool_symbol='port0',
                         world_from_base_zero_m=[[1., 0., 0., 0.]], e1_world_displacement_per_m=[1., 0., 0.],
                         fixed_rail_interval_m=[-1., 1.], center_world_X_bounds_m=[-1., 1.])
        chains[r] = [
            dict(task_id=r+'1', mode_id=r+'-first', tool_symbol='port0',
                 incoming_air_path=path(x, x, 1.), process=path(x, x, 1.)),
            dict(task_id=r+'2', mode_id=r+'-second', tool_symbol='port0',
                 incoming_air_path=path(x, y, 4. if r == 'A' else 6.), process=path(y, y, 2.))]
        exits.append(dict(robot_id=r, path=path(y, x, 1.)))
    # Register synthetic rail data in memory. The real composer builds both
    # clocks, checks rail bounds and passes interpolated positions to the oracle.
    payload = json.dumps(dict(robot_ids=list(routes), robots=robots, rail_velocity_epsilon_m_s=1e-8,
                              rail_topology='independent', model_assumptions={})).encode()
    profile = object.__new__(SharedRailStationProfile)
    object.__setattr__(profile, '_payload', payload)
    object.__setattr__(profile, 'profile_id', sha256(payload).hexdigest())
    components = dict(robot_chains=chains, final_exits=exits, run_id='ranked-pair')
    ex = compose_execution(components, [], profile, start_delays_s={'A': 2.}, screening_only=True)
    hint, = paired_windows(ex, completion_bound_s=11., additional_s=(1.,), maximum_seeds=1)
    hint['temporal_neural_ranking'] = dict(forecast_pair_checks=[
        dict(robot_a='A', robot_b='B', time_s=t, collision_risk_score=score) for t, score in forecasts])
    components.update(start_delay_hints_s=[hint['start_delays_s']],
                      start_air_node_wait_hints_s=[hint['air_node_waits_s']], start_delay_hint_sources=[hint])
    return components, profile


class PairedHintScheduleTests(unittest.TestCase):
    def run_hint(self, crossing, forecasts):
        with patch.object(sys, 'path', [str(B), *sys.path]):
            components, profile = scenario(crossing, forecasts)
            rows = []
            result = schedule_execution(components, [], profile, PointOracle(), max_candidates=1,
                                        minimum_all_robot_processing_overlap_s=3., on_record=rows.append)
        trial, = result['trials']
        self.assertEqual(trial['phase'], 'start_delay_hint')
        self.assertTrue(trial['exact_release_times'])
        self.assertEqual(trial['processing_overlap']['all_robots_processing_s'], 3.)
        self.assertEqual(rows[0]['forecast_score'], 1.)
        self.assertEqual(rows[0]['answer']['status'], 'clear')
        self.assertFalse(result['accepted'])
        self.assertFalse(result['joint_verified'])
        self.assertTrue(result['static_sampling_completion_required'])
        return result, trial['pair_result'], rows

    def test_streamed_digest_matches_the_published_clock_format(self):
        from shared_route_common_time import fingerprint
        value=dict(rows=[dict(time_s=i/30.,q=[-0.,1.5]) for i in range(8193)],
                   original_events=[dict(name='开胶',value=None)]*4097,accepted=False,
                   profile_id='test',other=[True,1.e-12])
        canon=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
        self.assertEqual(fingerprint(value),sha256(canon.encode('ascii')).hexdigest())
        value['rows'][-1]['time_s']=float('nan')
        with self.assertRaises(ValueError):
            fingerprint(value)

    def test_zero_wait_screen_keeps_validation_and_does_not_build_full_rows(self):
        from schedule_current_execution import check_original_time_screen
        for crossing in (True,False):
            with patch.object(sys,'path',[str(B),*sys.path]):
                components,profile=scenario(crossing,[(8.5,1.)])
                dense=compose_execution(components,[],profile,screening_only=True)['common_clock']
                curves=compose_execution(components,[],profile,screening_only=True,
                                        rejection_curves=True)['common_clock']
            self.assertNotIn('rows',curves)
            self.assertFalse(curves['joint_verified'])
            self.assertEqual(dense['original_events'],curves['original_events'])
            self.assertEqual(dense['rail_check'],curves['rail_check'])
            self.assertEqual(check_original_time_screen(dense,PointOracle()),
                             check_original_time_screen(curves,PointOracle()))
            with self.assertRaises(ValueError):
                compose_execution(components,[],profile,rejection_curves=True)

    def test_lower_rank_probe_observes_live_hold_and_creates_repair_witness(self):
        result, pair, rows = self.run_hint(True, [(8.5, 1.), (7., 0.)])
        self.assertEqual(len(rows), 2)
        self.assertEqual(pair['probe_source'], 'temporal_forecast_on_actual_commands')
        witness = pair['witness']
        self.assertEqual(witness['forecast_rank'], 2)
        self.assertEqual(witness['forecast_score'], 0.)
        self.assertAlmostEqual(witness['answer']['lower_bound_m'], 0.)
        self.assertEqual(witness['state_a']['phase'], 'hold')
        self.assertFalse(witness['state_a']['glue_on'])
        self.assertEqual(witness['state_b']['phase'], 'transfer')
        self.assertEqual(result['discovered_conflict_pairs'],
                         [dict(pair=['A', 'B'], candidate_index=0, time_s=7.)])
        self.assertFalse(pair['all_pairs_checked'])
        self.assertFalse(result['pair_schedule_verified'])

    def test_clear_forecast_still_finds_conflict_outside_predicted_time(self):
        result, pair, rows = self.run_hint(True, [(8.5, 1.)])
        self.assertEqual(rows[1]['time_s'], 0.)
        self.assertEqual(rows[1]['checking_phase'], 'screen')
        self.assertEqual(pair['status'], 'conflict')
        self.assertNotIn('forecast_rank', pair['witness'])
        self.assertLess(pair['witness']['answer']['lower_bound_m'], .007)
        self.assertFalse(result['pair_schedule_verified'])

    def test_high_risk_clear_candidate_still_checks_every_pair_on_full_clock(self):
        result, pair, rows = self.run_hint(False, [(8.5, 1.)])
        self.assertEqual(rows[1]['checking_phase'], 'screen')
        self.assertEqual(rows[1]['time_s'], 0.)
        self.assertTrue(result['pair_schedule_verified'])
        samples = result['selected_execution']['common_clock']['rows']
        self.assertTrue(pair['all_pairs_checked'])
        self.assertEqual(pair['checked_pairs'], 6 * len(samples))
        self.assertEqual(sum(row['checking_phase'] == 'full' for row in rows), 6 * len(samples))
