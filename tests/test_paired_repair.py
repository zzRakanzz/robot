import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from glueplan.fleet_repair import check_peers
from glueplan.launch_alignment import overlap
from glueplan.paired_repair import _probe, _progress, _when, align_paired_waits
from glueplan.station_fleet import optimize_verified_clock


def path(name, *events):
    times, commands, parts = [0.], [[0.] * 7], []
    for phase, duration in events:
        start = times[-1]
        times.append(start + duration)
        commands.append([commands[-1][0] + (phase != "wait")] + [0.] * 6)
        task = f"{name}{len(parts)}" if phase == "glue" else None
        parts.append(dict(phase=phase, start=start, end=times[-1], task=task, tool="t"))
    return dict(time_s=times, q7=commands, events=parts)


def pose(robot, command):
    return robot, command[0]


def clear(a, b):
    return .01


def example():
    paths = {
        "A": path("A", ("wait", .25), ("glue", .5), ("wait", .5), ("glue", .75)),
        "B": path("B", ("wait", .50), ("glue", .5), ("wait", 1.25), ("glue", .75)),
        "C": path("C", ("wait", .25), ("glue", 5.5)),
        "D": path("D", ("glue", 5.)),
    }
    return dict(paths=paths, pending=[], report=check_peers(paths, pose, clear))


class PairedRepairTests(unittest.TestCase):
    def test_end_to_end_on_four_arms(self):
        fleet = example()
        original = deepcopy(fleet)
        phases, progress = [], []
        result = optimize_verified_clock(
            fleet, {}, 1., [1.] * 6, 1., lambda *a: True, pose, clear, step_s=5.,
            max_trials=48, timing_risk=None, progress=progress.append, finish_phase=phases.append)
        self.assertEqual(fleet, original)
        self.assertEqual(phases[-1], "paired_waits")
        self.assertTrue(any(row["stage"] == "paired_wait" for row in progress))
        metrics = result["execution_metrics"]
        self.assertAlmostEqual(metrics["simultaneous_all_s"], 1.25)
        self.assertLess(metrics["makespan_s"], fleet["report"]["makespan_s"])
        self.assertEqual(result["report"], check_peers(result["paths"], pose, clear, step=.005))
        self.assertEqual(len(result["report"]["checks"]), 6)
        self.assertEqual(result["paired_waits"][0]["critical_launch"]["robot"], "C")
        for robot, new in result["paths"].items():
            old = original["paths"][robot]
            self.assertEqual(old["q7"], new["q7"])
            for a, b in zip(old["events"], new["events"], strict=True):
                for field in ("task", "phase", "tool"):
                    self.assertEqual(a[field], b[field])
                if a["phase"] != "wait":
                    self.assertAlmostEqual(a["end"]-a["start"], b["end"]-b["start"])

    def test_partial_unreviewed_or_zero_budget_never_probe(self):
        for fleet, limit in [(dict(example(), pending=["missing"]), 48),
                             (dict(example(), report={"passed": False}), 48),
                             (example(), 0)]:
            with patch("glueplan.paired_repair.opportunities") as steps:
                self.assertIs(align_paired_waits(fleet, pose, clear, limit=limit), fleet)
                steps.assert_not_called()

    def test_hold_conflict_rechecked_before_accepting_forecast(self):
        # At 855 ms B is stationary in the first proposal while D passes.
        # Both coarse grids miss this contact. The 5 ms grid must reject it.
        def distance(a, b):
            q = dict([a, b])
            return 0. if q.get("B") == 1. and abs(q.get("D", -1.) - .171) < .0001 else .01

        forecasts = []

        def risk(paths, pair, t):
            forecasts.append((pair, t))
            return .9 if int(paths["A"]["time_s"][3] * 4) % 2 else 0.

        fleet = example()
        self.assertTrue(check_peers(fleet["paths"], pose, distance, step=.005)["passed"])
        out = optimize_verified_clock(
            fleet, {}, 1., [1.] * 6, 1., lambda *a: True, pose, distance, step_s=5.,
            max_trials=3, timing_risk=risk, progress=lambda row: None, finish_phase=lambda p: None)
        trace = out["paired_waits"][0]
        self.assertEqual(trace["conflicts"][0]["pair"], ("B", "D"))
        self.assertAlmostEqual(trace["conflicts"][0]["time_s"], .855)
        self.assertGreater(trace["filtered"], 0)
        self.assertEqual(len(forecasts), trace["forecasts"])
        self.assertGreater(trace["changed"], 0)
        self.assertTrue(check_peers(out["paths"], pose, distance, step=.005)["passed"])
        self.assertGreater(trace["final_s"], trace["before_s"])

    def test_rejection_limit_keeps_reviewed_input(self):
        fleet = example()
        fleet["paths"]["D"] = path("D", ("glue", 6.))

        def narrow_slot(a, b):
            q = dict((a, b))
            if "D" in q:
                for r in ("A", "B"):
                    p = fleet["paths"][r]
                    at = np.interp(6*q["D"], p["time_s"], [x[0] for x in p["q7"]])
                    if r in q and abs(q[r]-at) > .001:
                        return 0.
            return .01

        fleet["report"] = check_peers(fleet["paths"], pose, narrow_slot, step=.005)
        self.assertTrue(fleet["report"]["passed"])
        with patch("glueplan.paired_repair._probe", wraps=_probe) as probe:
            out = align_paired_waits(fleet, pose, narrow_slot, limit=2)
            self.assertEqual(probe.call_count, 2)
        self.assertEqual(sum(r["screened"] for r in out["paired_waits"]), 2)
        self.assertEqual(out["paths"], fleet["paths"])
        self.assertEqual(out["report"], fleet["report"])

    def test_launch_has_a_separate_limit_and_rejects_unsafe_shift(self):
        def blocked_start(a, b):
            q = dict((a, b))
            return 0. if abs(q.get("C", -1.) - .1) < .0005 and q.get("D", 1.) < .157 else .01

        fleet = example()
        self.assertTrue(check_peers(fleet["paths"], pose, blocked_start, step=.005)["passed"])
        with patch("glueplan.paired_repair._probe", wraps=_probe) as probe:
            out = align_paired_waits(fleet, pose, blocked_start, limit=3)
            self.assertEqual(probe.call_count, 1 + 3)
        row = out["paired_waits"][0]
        self.assertEqual(row["screened"], 1)
        self.assertNotIn("critical_launch", row)
        self.assertEqual(fleet["paths"]["C"], out["paths"]["C"])
        self.assertGreater(overlap(out["paths"])[0], overlap(fleet["paths"])[0])

    def test_saturated_overlap_uses_no_geometry_probes(self):
        fleet = example()
        fleet["paths"]["B"] = deepcopy(fleet["paths"]["A"])
        with patch("glueplan.paired_repair._probe") as probe:
            out = align_paired_waits(fleet, pose, clear)
            self.assertEqual(fleet["paths"], out["paths"])
            probe.assert_not_called()

    def test_wait_boundary_roundoff_and_completed_arms(self):
        blocks = [(0., .1), (.3, .5)]
        offsets = np.array([[.25, .25]])
        for t, expected in [(.35, .1), (.60, .3), (.75, .5), (3., 1.)]:
            u = _progress(blocks, offsets, np.array([t]), 1.)[0]
            self.assertAlmostEqual(u, expected)
            self.assertLessEqual(_when(blocks, offsets, u)[0], t + 1.e-12)
        with self.assertRaises(ValueError):
            _when(blocks, offsets, .4)
