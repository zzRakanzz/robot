"""Independently anchored advances, with a common downstream phase."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from copy import deepcopy
import sys
import unittest

import glueplan

B = Path(glueplan.__file__).parent / "_engine/workspace/abb_planner_release/backend"
with patch.object(sys, "path", [str(B), *sys.path]):
    from sdk_joint_intervals import offset_frontier, shared_gap_candidates
    from sdk_exchange_search import _concurrency


def fixture(n):
    spans = {f"unit-{i}": [(1.,6.),(20.,24.)] for i in range(n)}
    spans["unit-1"] = [(1.,2.),(4.,8.),(20.,24.)]
    pivot = {r:len(seq)-1 for r,seq in spans.items()}
    credits = {r:{i:2.} for r,i in pivot.items()}
    credits["unit-1"] = {1:1.,2:0.}
    return spans,pivot,credits


class OffsetReservations(unittest.TestCase):
    def test_gain_from_different_transfers_without_losing_peer_overlap(self):
        for n in (3,4,5,8):
            spans,pivot,credits = fixture(n)
            base = _concurrency(spans,{})
            rows = offset_frontier(spans,pivot,credits,"unit-0",float("inf"))
            _,dt,selection,score = rows[0]
            self.assertEqual(dt,1.)
            self.assertEqual(selection,dict.fromkeys(spans,1))
            self.assertEqual(score[n],base[n]+1)
            self.assertGreaterEqual(score[2],base[2])
            self.assertEqual(pivot["unit-1"],2)
            self.assertEqual(rows,offset_frontier(dict(reversed(list(spans.items()))),
                             pivot,credits,"unit-0",float("inf")))

    def test_no_action_after_timeout_or_on_inactive_roster(self):
        spans,pivot,credits = fixture(4)
        self.assertFalse(offset_frontier(spans,pivot,credits,"unit-0",-1.))
        spans['idle'] = []
        self.assertFalse(offset_frontier(spans,pivot,credits,"unit-0",float("inf")))

    def test_reject_loss_of_two_arm_overlap(self):
        spans,pivot,credits = fixture(4)
        spans['unit-2'] = [(1.,9.),(20.,24.)]
        # Advancing unit-1 grows all-arm time, but drops a two-arm tail.
        self.assertFalse(offset_frontier(spans,pivot,credits,"unit-0",float("inf")))

    def test_compose_actual_credits_and_leave_input_unchanged(self):
        spans,pivot,credits = fixture(4)
        roster = list(spans)
        ends = {r:30.-i for i,r in enumerate(roster)}
        ops = {r:[dict(task_id=f"route{i}",incoming_air_path=dict(
            time_s=[0.,4.],op=i,glue_on=[False,False])) for i in range(len(seq))]
            for r,seq in spans.items()}
        components = dict(robot_chains=ops,run_id="in",assignment_id="a",final_exits=[])
        timing = dict(start_delays_s={},air_node_waits_s={"unit-1":{"air:unit-1:route1":{"1":.6}}})
        original = deepcopy((components,timing))
        def compress(r,path,*args,max_gain_s):
            ceiling = .4 if r=="unit-1" and path['op']==1 else credits[r][path['op']]
            dt = min(ceiling,max_gain_s)
            if not dt:
                return None
            return dict(path,time_s=[0.,4.-dt]),dict(robot_id=r,saved_s=dt)
        with patch('sdk_joint_intervals._intervals',return_value=(roster,spans,ends)), \
             patch('sdk_joint_intervals.compress_air_time',side_effect=compress):
            trial,info,controls = next(shared_gap_candidates(components,timing,"unit-0",
                SimpleNamespace(groups={}),arm_for=None,limits=None,air_speed=1.,
                deadline_s=float("inf"),progress=lambda _:None,stagger=True))
        # The simultaneous windows contribute [1,2], [3,6], [19,23].
        self.assertEqual(info["offset_overlap_s"][4],1.+3.+4.)
        self.assertEqual(info["saved_s"],1.)
        self.assertEqual(info["released_holds"]["unit-1"]["saved_s"],.6)
        self.assertEqual(info["prefix_end_s"],2.)
        self.assertFalse(controls["air_node_waits_s"]["unit-1"])
        self.assertFalse(trial["joint_verified"] or trial["accepted"])
        self.assertEqual(original,(components,timing))

