"""Timing policy uses both processing groups on one recomposed command clock."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import glueplan

B = Path(glueplan.__file__).parent / '_engine/workspace/abb_planner_release/backend'
with patch.object(sys, 'path', [str(B), *sys.path]):
    import temporal_reservation_policy as policy


def commands():
    robots = ('a', 'b', 'idle')
    profile = SimpleNamespace(robot_ids=robots, profile_id='paired',
        initial_q7=lambda robot: [0.] * 7,
        to_dict=lambda: dict(robots={r: dict(source_initial_tool_symbol='tip') for r in robots}))

    def path(start, end, seconds):
        return dict(q7=[[start] * 7, [end] * 7], time_s=[0., seconds], tool_symbol='tip')

    chains = {r: [] for r in robots}
    exits = []
    for r in robots[:2]:
        for i in range(3):
            chains[r].append(dict(robot_id=r, task_id=r+str(i), mode_id='mode'+r+str(i),
                tool_symbol='tip', order=i, incoming_bridge_id=None,
                incoming_air_path=path(i*.2, i*.2+.1, 2.),
                process=path(i*.2+.1, (i+1)*.2, 1.)))
        exits.append(dict(robot_id=r, path=path(3*.2, 0., 1.)))
    return profile, dict(robot_chains=chains, final_exits=exits, run_id='paired')


def hint(protected=None):
    def group(i):
        return {r: dict(task_id=r+str(i), mode_id='mode'+r+str(i)) for r in ('a','b')}
    source = dict(source_clock_sha256='base', selected_tasks=group(0))
    if protected is not None:
        source['protected_tasks'] = group(protected)
    return dict(start_delays_s={'a': 1., 'b': 1., 'idle': 0.}, source=source)


class PairedReleaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, 'path', [str(B), *sys.path]))
        profile, self.components = commands()
        self.policy = policy.TemporalProposalRanker(
            B/'neural_temporal/temporal_ranker.npz', profile, lambda *args: None)

    def order(self, hints, waits=None):
        return self.policy.order_release_hints(self.components, hints, waits or {}, completion_bound_s=15.)

    def test_each_proposal_keeps_its_own_wait_and_forecast_cache_key(self):
        first,second=hint(1),hint(1)
        first['air_node_waits_s']={}
        second['air_node_waits_s']={'a': {'air:a:a1': {'0': 1.25}}}
        with patch.object(self.policy,'_forecast_pair',return_value=.2):
            self.order([first,second])
        a,b=[p['source']['temporal_neural_ranking'] for p in (first,second)]
        self.assertNotEqual(a['proposal_sha256'],b['proposal_sha256'])
        self.assertAlmostEqual(b['predicted_Cmax_s']-a['predicted_Cmax_s'],1.25)
        self.assertNotEqual(a['forecast_pair_checks'],b['forecast_pair_checks'])
        self.assertEqual(self.policy.proposals,2)

    def test_protected_window_changes_rank_and_cache_identity(self):
        first, second, single = hint(1), hint(2), hint()
        def risk(chains, times, a, b, at):
            return .9 if at == 6. and b == 'idle' else .1
        with patch.object(self.policy, '_forecast_pair', side_effect=risk):
            ordered = self.order([first, second, single])
            self.assertIs(ordered[-1], first)
            self.assertEqual(self.policy.proposals, 3)
            self.assertEqual(self.policy.cached_proposals, 0)
            self.order([hint(2), hint(), hint(1)])
            self.assertEqual(self.policy.cached_proposals, 3)
        scores = [h['source']['temporal_neural_ranking'] for h in (first, second, single)]
        self.assertEqual([s['collision_risk_score'] for s in scores], [.9, .1, .1])
        self.assertEqual([s['sampled_pair_windows'] for s in scores], [21, 24, 12])
        self.assertEqual(len({s['proposal_sha256'] for s in scores}), 3)

    def test_loaded_network_evaluates_actual_union_once_including_idle_peer(self):
        def describe(robot, state):
            q = np.asarray(state['q7'])
            xyz = np.column_stack((np.arange(7)*.1, q, np.zeros(7)))
            return dict(q=q, bounds=np.tile([-1.,1.], (7,1)), axis_points_m=xyz,
                axis_directions=np.tile([0.,0.,1.], (7,1)), prismatic=np.r_[1., np.zeros(6)],
                process_point_m=xyz[-1]+[0,0,.05], outlet_m=xyz[-1],
                spray_axis=np.array([0.,0.,1.]), virtual_extension_m=.05)
        self.policy.describe = describe
        self.policy._normalizer=lambda a,b:dict(origin_world_m=[0,0,0], length_scale_m=2.)
        proposal = hint(1)
        proposal['source']['protected_tasks']['b'] = proposal['source']['selected_tasks']['b']
        waits = {'a': {'air:a:a1': {'0': 1.}}}
        with patch.object(policy, 'compose_execution', wraps=policy.compose_execution) as compose:
            self.order([proposal], waits)
            compose.assert_called_once()
        score = proposal['source']['temporal_neural_ranking']
        samples = score['forecast_pair_checks']
        # First process ends at 4, then a waits one second on its air path.
        # Its next actual start is 7 rather than 6.
        expected = {(a,b,t) for a,b in [('a','b'),('a','idle'),('b','idle')]
                    for t in ([1.,2.,3.,4.,4.5,5.,5.5,7.,8.] if a == 'a' else [1.,2.,3.,4.])}
        self.assertEqual(score['air_wait_sample_count'],6)
        self.assertEqual({s['time_s'] for s in samples if s['air_wait_sample']},{4.,4.5,5.})
        self.assertEqual({(s['robot_a'],s['robot_b'],s['time_s']) for s in samples}, expected)
        self.assertEqual(len(samples), len(expected))
        self.assertEqual(self.policy.windows, len(expected))
        self.assertFalse(score['physical_acceptance_claimed'])
        self.assertEqual(score['collision_risk_score'], max(s['collision_risk_score'] for s in samples))

