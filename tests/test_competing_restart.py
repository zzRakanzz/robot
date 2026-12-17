"""Cross-branch recovery bookkeeping and restart, with no CAD dependency."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from glueplan.fleet_repair import recover_missing


class Cartesian:
    axis_bounds = np.tile([-1., 1.], (7, 1))

    def point_and_jacobian(self, q):
        return q[:3], None, np.eye(3, 7), None


class Order:
    def scores(self, arm, centre, target, directions, turn):
        # The first .60-radius proposal clears both starting postures.
        scores = np.zeros(len(directions))
        scores[1] = turn
        return scores


def path(jobs=()):
    return dict(time_s=[0., 1.], q7=[[0.] * 7] * 2,
                events=[dict(phase='air', task=None, start=0., end=1.)] +
                       [dict(phase='glue', task=k, start=0., end=1.) for k in jobs])


class CompetingRestart(unittest.TestCase):
    def setUp(self):
        self.checked = []
        self.snapshots = []

    def solve(self, tasks=('A',), *, reject_first=False, competing_goals=False,
              resume=None, save=None):
        paths = resume['paths'] if resume else {'r': path()}
        curves = {k: [[0., 0., 0.], [.01, 0., 0.]] for k in tasks}
        seeds = [dict(robot='r', tool='tip', index=0, goal=0, q=[0.] * 6 + [w])
                 for w in (0., .2)]

        if competing_goals:
            seeds[1]['goal'] = 1  # A repeat goal waits until the primary group finishes.
        queries = 0

        def clearance(robot, tool, q):
            nonlocal queries
            queries += 1
            if competing_goals and queries <= 25 + 24:
                return 0.  # Exhaust the first endpoint's lead before the second is opened.
            return .02 if min(np.linalg.norm(q[3:] - s['q'][3:]) for s in seeds) > .320001 else 0.

        def recover(task, curve, current, arm, seed, *args, **kw):
            if kw['process_hint'] is None:
                return dict(stage='follow', feedback=dict(
                    visited=0, blocked_u=float(seed['goal']), reason='no_local_step'))
            self.checked.append((task, seed['q'][-1]))
            candidate = dict(stage='static_pass', trip=path([task]), robot='r', anchor=0, samples=3)
            if not kw['accept_trip'](candidate):
                candidate['stage'] = 'peer_conflict'
            return candidate

        def schedule(current, *args, **kwargs):
            jobs = [e['task'] for e in current['r']['events'] if e['phase'] == 'glue']
            return dict(joint_verified=not (reject_first and len(self.checked) == 1),
                        rejected=[], forecasts=[], advance_s=0., report=dict(makespan_s=1.),
                        paths={'r': path(jobs + [self.checked[-1][0]])})

        with (patch('glueplan.route_recovery.local_entry_pools',
                    side_effect=lambda _, pending, *rest, allowed_owners=None: {k: list(seeds) for k in pending}),
              patch('glueplan.route_recovery.recover_trip', side_effect=recover),
              patch('glueplan.fleet_repair.schedule_trip', side_effect=schedule),
              patch('glueplan.approach_seed.approach_seed',
                    return_value=dict(stage='budget', queries=30)),
              patch('glueplan.body_field.BlockedPoseOrder', return_value=Order())):
            return recover_missing(
                paths, curves, {('r', 'tip'): Cartesian()}, clearance, None, None, None,
                allowed_waits=lambda *a: [], max_trials=2, axis_speeds=np.ones(7),
                geometry=object(), search_state=resume['search_state'] if resume else None,
                on_accept=save or self.snapshots.append)

    def test_same_goal_second_posture_can_avoid_peer(self):
        result = self.solve(reject_first=True)
        self.assertEqual(self.checked, [('A', 0.), ('A', .2)])
        self.assertEqual([r['stage'] for r in result['attempts']], ['peer_conflict', 'accepted'])
        self.assertEqual(result['pending'], [])

    def test_a_superseded_posture_keeps_its_actual_queries(self):
        result = self.solve(competing_goals=True)
        self.assertEqual(self.checked, [('A', .2)])
        for rows in (result['attempts'], self.snapshots[0]['attempts']):
            self.assertCountEqual([r['stage'] for r in rows], ['accepted', 'superseded'])
            stats = {r['stage']: r['branch_stats'] for r in rows}
            # The lead spent its 24 wide probes. Its next probe is queued, not charged.
            self.assertEqual(stats['superseded']['seed_queries'], 25 + 24)
            self.assertIsNone(stats['superseded']['first_hit'])
            self.assertEqual(stats['accepted']['seed_queries'], 26)

    def test_unstarted_curve_has_no_attempt_and_reuses_turn_scores_after_restart(self):
        class Paused(Exception):
            pass

        def pause(snapshot):
            self.snapshots.append(json.loads(json.dumps(snapshot)))
            raise Paused

        with patch('glueplan.human_turn.human_turn_scores',
                   side_effect=[np.array([.8]), np.array([.2])]) as model:
            with self.assertRaises(Paused):
                self.solve(('A', 'B'), save=pause)
            saved = self.snapshots[0]
            self.assertEqual(saved['pending'], ['B'])
            self.assertEqual({row['task'] for row in saved['attempts']}, {'A'})
            self.assertEqual(saved['search_state']['turn_scores'], {'A': [.8], 'B': [.2]})
            self.assertEqual(model.call_count, 2)
            result = self.solve(('A', 'B'), resume=saved)
            self.assertEqual(model.call_count, 2)
        self.assertEqual(result['pending'], [])
        self.assertEqual(result['human_turn_forwards'], 2)
        self.assertEqual(self.checked, [('A', 0.), ('B', 0.)])
        winner, = (row for row in result['attempts'] if row['stage'] == 'accepted')
        self.assertAlmostEqual(winner['human_turn']['turn_score'], .2)

