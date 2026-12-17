"""Synthetic reachable_modes regressions. No ABB geometry or real robot result."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from glueplan import InputError, Planner


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/synthetic"


class CandidateAxisLimitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "station.json").write_bytes((EXAMPLE / "station.json").read_bytes())
        self.data = json.loads((EXAMPLE / "problem.json").read_text(encoding="utf-8"))

    def planner(self):
        (self.root / "problem.json").write_text(json.dumps(self.data), encoding="utf-8")
        return Planner(self.root, results_dir=self.root / "runs")

    def test_shorter_rail_keeps_alternatives_and_witnesses(self):
        self.data["robots"]["robot_1"]["axis_bounds"][0][1] = .26
        with self.planner() as sdk:
            report = sdk.validate()["model"]["axis_screen"]
            allocation = sdk.allocate()
            self.assertEqual(report, allocation["axis_screen"])
            self.assertEqual((report["passing_mode_count"], report["passing_transfer_count"]), (14, 66))
            self.assertEqual(len(report["rejected"]), 16)
            for issue in report["rejected"]:
                self.assertEqual((issue["robot_id"], issue["reason"], issue["unit"]),
                                 ("robot_1", "axis_bounds", "m"))
                self.assertGreater(issue["value"], issue["bounds"][1])
            self.assertEqual(allocation["assigned_task_count"], 8)
            plan = sdk.plan(allocation)
            self.assertFalse(plan["missing_connections"])
            self.assertTrue(all(n["q"][0] <= .26 for n in plan["robot_chains"]["robot_1"]))
            self.assertEqual(sdk.catalog(), self.data)

    def test_lower_rail_speed_removes_transfers_before_assignment(self):
        self.data["robots"]["robot_1"]["axis_speed_limits"][0] = .175
        with self.planner() as sdk:
            allocation = sdk.allocate()
            screen = allocation["axis_screen"]
            self.assertEqual((screen["passing_mode_count"], screen["passing_transfer_count"]), (16, 60))
            for issue in screen["rejected"]:
                self.assertIn("proposal_id", issue)
                self.assertEqual((issue["unit"], issue["limit"]), ("m/s", .175))
                self.assertAlmostEqual(issue["value"], .35)
            self.assertFalse(allocation["robot_chains"]["robot_1"])
            self.assertEqual(allocation["assigned_task_count"], 8)
            self.assertFalse(sdk.plan(allocation)["missing_connections"])

    def test_internal_joint_speed_excludes_whole_mode_and_reassigns(self):
        process = self.data["modes"][0]["process"]
        process["q7"].insert(1, [.21, -.1])
        process["time_s"].insert(1, .1)
        with self.planner() as sdk:
            result = sdk.allocate(["path_1"])
            issue, = result["axis_screen"]["rejected"]
            self.assertEqual((issue["mode_id"], issue["sample_index"], issue["axis_index"]),
                             ("path_1_robot_1", 1, 1))
            self.assertEqual((issue["reason"], issue["unit"], issue["limit"], issue["value"]),
                             ("axis_speed", "rad/s", 1., 2.))
            self.assertEqual(result["robot_chains"]["robot_2"][0]["task_id"], "path_1")
            self.assertFalse(sdk.plan(result)["missing_connections"])

    def test_fast_duplicate_route_cannot_displace_valid_transfer(self):
        original = self.data["transfers"][0]
        too_fast = deepcopy(original)
        too_fast["proposal_id"] = "too_fast"
        too_fast["time_s"][-1] /= 2
        self.data["transfers"].append(too_fast)
        self.data["modes"][1]["new_numeric_process_pass"] = False
        with self.planner() as sdk:
            result = sdk.allocate(["path_1"])
            link = result["robot_chains"]["robot_1"][0]["transfer"]
            self.assertEqual(link["path_id"], original["proposal_id"])
            self.assertFalse(sdk.plan(result)["missing_connections"])
            link["path_id"] = "too_fast"
            self.assertTrue(sdk.plan(result)["missing_connections"])

    def test_missing_exit_does_not_generate_a_return_command(self):
        self.data["modes"][1]["new_numeric_process_pass"] = False
        edge = next(e for e in self.data["transfers"]
                    if e["source_mode_id"] == "path_1_robot_1" and e["target_task_id"] == "@initial")
        edge["q7"].insert(1, [.1, 3.1])
        edge["time_s"].insert(1, .5)
        with self.planner() as sdk:
            result = sdk.allocate(["path_1"])
            issue, = result["axis_screen"]["rejected"]
            self.assertEqual((issue["unit"], issue["bounds"]), ("rad", [-3., 3.]))
            plan = sdk.plan(result)
            self.assertEqual(plan["missing_connections"][0]["phase"], "exit")
            self.assertEqual(plan["robot_chains"]["robot_1"][-1]["q"], [.25, .15])
            self.assertFalse(sdk.verify(plan, static_checker=lambda *a: True,
                                        pair_checker=lambda *a: True)["accepted"])

    def test_no_modes_pass_does_not_verify_idle_schedule(self):
        for robot in self.data["robots"].values():
            robot["axis_bounds"][0][1] = .1
        with self.planner() as sdk:
            allocation = sdk.allocate()
            self.assertEqual(allocation["assigned_task_count"], 0)
            plan = sdk.plan(allocation)
            self.assertEqual(plan["unresolved_task_ids"], sorted(self.data["task_points"]))
            rejected = sdk.verify(plan, static_checker=lambda *a: True, pair_checker=lambda *a: True)
            self.assertEqual(rejected["status"], "unresolved_tasks")
            self.assertFalse(rejected["accepted"])
            self.assertFalse(rejected["joint_verified"])

    def test_invalid_structure_is_not_hidden_by_limit_violation(self):
        path = self.data["modes"][0]["process"]
        path["q7"].insert(1, [4., .1])
        path["time_s"].insert(1, .5)
        path["q7"][-1].pop()
        with self.assertRaisesRegex(InputError, "Invalid axis state"):
            self.planner()
        path["time_s"][1] = 0.
        with self.assertRaisesRegex(InputError, "durations"):
            self.planner()

    def test_single_robot_subset_and_no_pair_callback(self):
        self.data["robots"] = {"robot_1":self.data["robots"]["robot_1"]}
        for field in ("modes","transfers"):
            self.data[field] = [row for row in self.data[field] if row["robot_id"]=="robot_1"]
        with self.planner() as sdk:
            outcome = sdk.allocate(["path_1", "path_4"])
            plan = sdk.plan(outcome)
            self.assertFalse(plan["missing_connections"])
            self.assertEqual(outcome["assigned_task_count"], 2)
            self.assertTrue(sdk.verify(plan, static_checker=lambda *a: True)["accepted"])
            self.assertEqual({row["phase"] for row in plan["robot_chains"]["robot_1"] if row["gun_on"]},
                             {"dispense_move"})
            self.assertFalse(sdk.verify(plan, static_checker=lambda *a: False)["accepted"])

    def test_progressive_clock_matches_boundary_and_terminal_states(self):
        with self.planner() as sdk:
            plan = sdk.plan(sdk.allocate(["path_1","path_2","path_5"]))
            self.assertFalse(sdk.verify(plan,static_checker=lambda *a: True)["accepted"])
            def check(rid, q, this_time):
                rows = plan["robot_chains"][rid]
                i = max(k for k,v in enumerate(rows) if v["time_s"]<=this_time)
                expected = rows[i]["q"]
                if i+1 < len(rows):
                    frac = (this_time-rows[i]["time_s"])/(rows[i+1]["time_s"]-rows[i]["time_s"])
                    expected = [x+(y-x)*frac for x,y in zip(expected,rows[i+1]["q"])]
                self.assertEqual(q,expected)
                return True
            self.assertTrue(sdk.verify(plan,static_checker=check,pair_checker=lambda *a: True)["accepted"])

    def test_invalid_robot_definition_is_fatal(self):
        robot = self.data["robots"]["robot_1"]
        for field, value in (("axis_bounds", [[2., 1.], [-3., 3.]]), ("initial_q", [-1., 0.]),
                             ("axis_speed_limits", [.35, 0.])):
            with self.subTest(field=field):
                old = robot[field]
                robot[field] = value
                with self.assertRaises(InputError):
                    self.planner()
                robot[field] = old

    def test_mixed_axis_counts_check_the_last_joint(self):
        robot = self.data["robots"]["robot_1"]
        robot["initial_q"].append(0.)
        robot["axis_bounds"].append([-1., 1.])
        robot["axis_speed_limits"].append(.2)
        for mode in self.data["modes"]:
            if mode["robot_id"] == "robot_1":
                for row in mode["process"]["q7"]:
                    row.append(0.)
        for edge in self.data["transfers"]:
            if edge["robot_id"] == "robot_1":
                for row in edge["q7"]:
                    row.append(0.)
        edge = self.data["transfers"][0]
        edge["q7"].insert(1, [.1, .05, -.25])
        edge["time_s"].insert(1, .5 * edge["time_s"][-1])
        with self.planner() as sdk:
            issue, = sdk.validate()["model"]["axis_screen"]["rejected"]
            self.assertEqual((issue["reason"], issue["unit"], issue["axis_index"], issue["limit"]),
                             ("axis_speed", "rad/s", 2, .2))
            self.assertEqual(issue["proposal_id"], edge["proposal_id"])

    def test_filter_matches_the_registered_roster(self):
        fixture = self.data
        for count in (2, 3, 5):
            with self.subTest(count=count):
                self.data = deepcopy(fixture)
                if count == 5:
                    self.data["robots"]["robot_5"] = deepcopy(self.data["robots"]["robot_1"])
                    for field in ("modes", "transfers"):
                        extra = [row for row in fixture[field] if row["robot_id"] == "robot_1"]
                        self.data[field].extend(json.loads(json.dumps(extra).replace("robot_1", "robot_5")))
                else:
                    self.data["robots"] = dict(list(self.data["robots"].items())[:count])
                    for field in ("modes", "transfers"):
                        self.data[field] = [row for row in self.data[field] if row["robot_id"] in self.data["robots"]]
                self.data["robots"]["robot_1"]["axis_bounds"][0][1] = .1
                with self.planner() as sdk:
                    allocation = sdk.allocate(["path_1"])
                    self.assertEqual(len(allocation["robot_chains"]), count)
                    self.assertFalse(allocation["robot_chains"]["robot_1"])
                    self.assertEqual(allocation["assigned_task_count"], 1)
                    self.assertFalse(sdk.plan(allocation)["missing_connections"])

    def test_partial_selection_reports_unassigned_without_whole_plan_acceptance(self):
        for robot in self.data["robots"].values():
            robot["axis_bounds"][0][1] = .26
        with self.planner() as sdk:
            plan = sdk.plan(sdk.allocate(["path_1", "path_2"]))
            self.assertEqual(plan["unresolved_task_ids"], ["path_2"])
            self.assertTrue(any(row["gun_on"] for chain in plan["robot_chains"].values() for row in chain))
            self.assertFalse(sdk.verify(plan, static_checker=lambda *a: True,
                                        pair_checker=lambda *a: True)["accepted"])

    def test_transfer_identity_and_endpoint_must_be_consistent(self):
        first, second = self.data["transfers"][:2]
        old = first["proposal_id"]
        first["proposal_id"] = second["proposal_id"]
        with self.assertRaisesRegex(InputError, "duplicate proposal_id"):
            self.planner()
        first["proposal_id"] = old
        first["q7"][-1][0] = .22
        with self.assertRaisesRegex(InputError, "endpoint mismatch"):
            self.planner()


if __name__ == "__main__":
    unittest.main()
