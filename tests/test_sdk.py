import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from glueplan import Planner, import_station, InputError, GeometryCallbackError


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/synthetic"


class SDKTests(unittest.TestCase):
    def _verified_fixture(self, sdk):
        robots = sdk.backend.problem["robots"]
        def static(r, q, t):
            return all(lo <= x <= hi for x, (lo,hi) in zip(q, robots[r]["axis_bounds"]))
        def pair(a, qa, b, qb, t):
            return abs(robots[a]["geometry_base_m"][0] + qa[0]
                       - robots[b]["geometry_base_m"][0] - qb[0]) >= .007
        return sdk.verify(sdk.plan(sdk.allocate()), static_checker=static, pair_checker=pair)

    def test_success_then_static_rejection_does_not_inherit_acceptance(self):
        with tempfile.TemporaryDirectory() as td, Planner(EXAMPLE, results_dir=td) as sdk:
            verified = self._verified_fixture(sdk)
            self.assertTrue(verified["accepted"])
            rejected = sdk.verify(verified, static_checker=lambda r,q,t: False, pair_checker=lambda *args: True)
            self.assertEqual(rejected["status"], "static_rejected")
            self.assertFalse(rejected["accepted"])
            self.assertFalse(rejected["joint_verified"])
            self.assertNotIn("verification", rejected)

    def test_success_then_pair_rejection_or_missing_callbacks_is_unaccepted(self):
        with tempfile.TemporaryDirectory() as td, Planner(EXAMPLE, results_dir=td) as sdk:
            verified = self._verified_fixture(sdk)
            rejected = sdk.verify(verified, static_checker=lambda r,q,t: True,
                                  pair_checker=lambda a,qa,b,qb,t: abs(qa[0]-qb[0]) >= .007)
            self.assertEqual(rejected["status"], "pair_rejected")
            self.assertFalse(rejected["accepted"])
            self.assertFalse(rejected["joint_verified"])
            pending = sdk.verify(verified)
            self.assertEqual(pending["status"], "geometry_callbacks_required")
            self.assertFalse(pending["accepted"])
            self.assertFalse(pending["joint_verified"])

    def test_callback_exception_has_unaccepted_partial_result(self):
        with tempfile.TemporaryDirectory() as td, Planner(EXAMPLE, results_dir=td) as sdk:
            verified = self._verified_fixture(sdk)
            def fail(*args):
                raise RuntimeError("geometry service unavailable")
            with self.assertRaises(GeometryCallbackError) as caught:
                sdk.verify(verified, static_checker=fail, pair_checker=lambda *args: True)
            rejected = caught.exception.partial_result
            self.assertEqual(rejected["status"], "geometry_callback_error")
            self.assertFalse(rejected["accepted"])
            self.assertFalse(rejected["joint_verified"])
            self.assertNotIn("verification", rejected)

    def test_problem_content_change_invalidates_actual_old_allocation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for file in ("station.json", "problem.json"):
                (root/file).write_bytes((EXAMPLE/file).read_bytes())
            old_manifest = (root/"station.json").read_bytes()
            original = import_station(root)
            with Planner(original, results_dir=root/"runs") as sdk:
                allocation = sdk.allocate()
                problem = json.loads((root/"problem.json").read_text())
                problem["robots"]["robot_1"]["axis_speed_limits"][0] /= 2
                (root/"problem.json").write_text(json.dumps(problem))
                self.assertEqual((root/"station.json").read_bytes(), old_manifest)
                changed = import_station(root)
                self.assertNotEqual(original.identity, changed.identity)
                with self.assertRaises(InputError):
                    sdk.plan(allocation)
                with Planner(changed, results_dir=root/"new") as new_sdk:
                    # No artificial hash edits: the real old allocation must fail.
                    with self.assertRaises(InputError):
                        new_sdk.plan(allocation)

    def test_actual_product_allocator_and_complete_trajectories(self):
        with tempfile.TemporaryDirectory() as td:
            with Planner(import_station(EXAMPLE), results_dir=Path(td)/"runs") as sdk:
                allocation = sdk.allocate()
                self.assertEqual(allocation["assigned_task_count"], 8)
                self.assertEqual(allocation["unresolved_task_ids"], [])
                self.assertFalse(allocation["accepted"])
                self.assertFalse(allocation["per_task_initial_reset"])
                self.assertEqual(len([c for c in allocation["robot_chains"].values() if c]), 4)
                plan = sdk.plan(allocation)
                self.assertEqual(plan["missing_connections"], [])
                self.assertEqual(sdk.verify(plan)["status"], "geometry_callbacks_required")
                # The synthetic physical model is a point robot translated by
                # its rail position, with declared 10 m separated base origins.
                robots = sdk.backend.problem["robots"]
                def static(r, q, t):
                    return all(lo <= x <= hi for x, (lo, hi) in zip(q, robots[r]["axis_bounds"]))
                def pair(a, qa, b, qb, t):
                    xa = robots[a]["geometry_base_m"][0]+qa[0]
                    xb = robots[b]["geometry_base_m"][0]+qb[0]
                    return abs(xa-xb) >= .007
                verified = sdk.verify(plan, static_checker=static, pair_checker=pair)
                self.assertTrue(verified["joint_verified"])
                self.assertGreater(verified["verification"]["check_count"], 100)
                self.assertFalse(verified["controller_certified"])
                for rid, nodes in plan["robot_chains"].items():
                    self.assertEqual(nodes[-1]["q"], robots[rid]["initial_q"])
                exported = sdk.export(verified, destination=Path(td)/"exports")
                self.assertEqual(len(exported["files"]), 5)
                for file in exported["files"][1:]:
                    with open(file, encoding="utf-8-sig", newline="") as stream:
                        reader = csv.reader(stream)
                        widths = {len(row) for row in reader}
                        self.assertEqual(widths, {11})

    def test_geometry_gate_rejects_an_actual_overlap(self):
        with tempfile.TemporaryDirectory() as td, Planner(EXAMPLE, results_dir=td) as sdk:
            plan = sdk.plan(sdk.allocate())
            robots = sdk.backend.problem["robots"]
            # All bodies placed at the same origin: a meaningful negative
            # control that the all-pair gate must reject at t=0.
            verified = sdk.verify(plan, static_checker=lambda r,q,t: True,
                pair_checker=lambda a,qa,b,qb,t: abs(qa[0]-qb[0]) >= .007)
            self.assertEqual(verified["status"], "pair_rejected")
            self.assertFalse(verified["joint_verified"])
            self.assertEqual(verified["witness"]["time_s"], 0.)

    def test_bad_rail_domain_cannot_enter_allocator(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = json.loads((EXAMPLE/"station.json").read_text())
            problem = json.loads((EXAMPLE/"problem.json").read_text())
            problem["modes"][0]["process"]["q7"][0][0] = 4.
            (root/"station.json").write_text(json.dumps(manifest))
            (root/"problem.json").write_text(json.dumps(problem))
            with self.assertRaises(InputError):
                Planner(root, results_dir=root/"runs")

    def test_other_station_allocation_not_relabelled(self):
        with tempfile.TemporaryDirectory() as td, Planner(EXAMPLE, results_dir=td) as sdk:
            allocation = sdk.allocate()
            allocation["input_sha256"] = "changed-input"
            with self.assertRaises(InputError):
                sdk.plan(allocation)

    def test_safe_zip_import_and_traversal_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td);file = root/"fixture.zip"
            with zipfile.ZipFile(file, "w") as z:
                for name in ("station.json", "problem.json"):
                    z.write(EXAMPLE/name, name)
            loaded = import_station(file, extract_to=root/"imported")
            self.assertEqual(loaded.backend, "reachable_modes")
            evil = root/"bad.zip"
            with zipfile.ZipFile(evil, "w") as z:
                z.writestr("../escape.txt", "bad")
            with self.assertRaises(InputError):
                import_station(evil, extract_to=root/"bad")
            self.assertFalse((root/"escape.txt").exists())


if __name__ == "__main__":
    unittest.main()

