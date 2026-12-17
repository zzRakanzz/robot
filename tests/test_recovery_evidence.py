"""Local single-arm recovery must never transfer multi-arm acceptance."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from glueplan.route_pool import _read_recovered_pool, combine_route_candidates
from glueplan.corridor_recovery import surface_distance_proxy


class RecoveryEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pool_file = root / "recovery_pool.json"
        self.observations = root / "observations.jsonl"
        self.review = root / "single_review.json"
        self.review.write_bytes(b"{}")
        domain = dict(physical={"cad":"B"}, frames={"arm":[]})
        scene = hashlib.sha256(json.dumps(domain,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        poses = [[0.]*7, [.001]+[0.]*6]
        self.samples = [dict(physical_scene=scene, observation_id=i,
            robot_id="arm", tool_symbol="tip", valid=True, q7=list(pose), self_lower_bound_m=.002,
            body_scenarios=[dict(shift_m=x, status="separated",lower_bound_m=.0011)
                            for x in (0.,.001,-.001)]) for i,pose in enumerate(poses)]
        proof = dict(physical_scene=scene, current_required_sampling_complete=True,
            body_shifts_m=[0.,-.001,.001], thresholds_m=dict(body=.001,self=.001),
            source_result_file=str(self.review), observation_file=str(self.observations),
            observation_ids=[0,1],joint_time_inherited=False)
        row = dict(robot_id="arm",tool_symbol="tip",static_component=proof,
                   body_self_verified=True,current_numeric_pass=True)
        mode = dict(row,mode_id="m",task_id="seam",generation_metadata={
            "single_review_sha256":hashlib.sha256(b"{}").hexdigest()},
            process=dict(q7=poses,time_s=[0.,.01],source_u=[0.,1.]),
            whole_process_reachable=True,source_points_and_order_unchanged=True)
        link = dict(row,air_path_id="a",glue_on=False,q7=poses,
                    time_s=[0.,.01],tool_symbols=["tip","tip"])
        self.payload = dict(schema="user_entry_mode_feedback/v1",profile_id="profile",
            physical_components=domain["physical"],base_frames=domain["frames"],
            source_task_references={"seam":{}},joint_evidence_inherited=False,
            modes=[mode],paths=[link])

    def load(self):
        self.observations.write_text("".join(json.dumps(x)+"\n" for x in self.samples), encoding="utf8")
        self.pool_file.write_text(json.dumps(self.payload),encoding="utf8")
        pool, receipt = _read_recovered_pool(self.pool_file)
        self.assertEqual(receipt["tasks"],["seam"])
        return combine_route_candidates([pool])

    def test_no_peer_certificate(self):
        self.assertFalse(self.load()["modes"][0]["joint_verified"])

    def ingress_pair(self):
        link = self.payload["paths"][0]
        link.update(phase="closed_gun_entry", anchor_source=dict(
            input="first", anchor_id="i", initial_air_path_sha256="a"*64,
            initial_prefix_current_sampling_verified=False,
            anchor_q7=list(link["q7"][0]), anchor_tool_symbol="tip"))
        other = deepcopy(self.payload)
        other["paths"][0]["anchor_source"].update(
            input="second", anchor_id="j", initial_air_path_sha256="b"*64)
        return self.payload, other

    def test_identical_entry_keeps_one_complete_source(self):
        first, other = self.ingress_pair()
        merged = combine_route_candidates([first, other])
        self.assertEqual(len(merged["paths"]), 1)
        edge = merged["paths"][0]
        self.assertEqual(edge["anchor_source"], first["paths"][0]["anchor_source"])
        self.assertFalse(edge["joint_verified"])

    def test_different_entry_evidence_conflicts(self):
        first, other = self.ingress_pair()
        for key, value in [("anchor_q7", [1.]*7), ("anchor_tool_symbol", "tip2"),
                           ("initial_prefix_current_sampling_verified", True),
                           ("time_s", [0.,.02]), ("q7", [[0.]*7,[.002]+[0.]*6])]:
            changed = deepcopy(other)
            edge = changed["paths"][0]
            target = edge if key in edge else edge["anchor_source"]
            target[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,"contradictory"):
                combine_route_candidates([first, changed])

    def test_verified_prefix_provenance_is_significant(self):
        pair = self.ingress_pair()
        for pool in pair:
            pool["paths"][0]["anchor_source"]["initial_prefix_current_sampling_verified"] = True
        with self.assertRaisesRegex(ValueError,"contradictory"):
            combine_route_candidates(pair)

    def test_wrong_pose_or_tool(self):
        self.samples[1]["q7"][0] += .0001
        with self.assertRaises(ValueError):self.load()
        self.samples[1]["q7"][0] = .001
        self.payload["paths"][0]["tool_symbols"][-1]="other"
        with self.assertRaises(ValueError):self.load()

    def test_unverified_displacement(self):
        self.samples[1]["body_scenarios"][-1]["lower_bound_m"]=.00099
        with self.assertRaises(ValueError):self.load()

    def test_missing_observation_and_gap(self):
        self.samples.pop()
        with self.assertRaises(ValueError):self.load()

    def test_stale_review(self):
        self.review.write_bytes(b'{"stale":true}')
        with self.assertRaises(ValueError):self.load()

    def test_scene_changed(self):
        self.payload["physical_components"]["cad"]="new vehicle"
        with self.assertRaises(ValueError):self.load()

    def test_switched_order(self):
        self.payload["modes"][0]["process"]["source_u"]=[1.,0.]
        with self.assertRaises(ValueError):self.load()

    def test_time_gap(self):
        self.payload["paths"][0]["time_s"][-1]=.10
        with self.assertRaises(ValueError):self.load()

    def test_distance_band_includes_both_exterior_faces(self):
        import numpy as np
        fn,pitch=surface_distance_proxy([[-.5,0,0],[.5,0,0]],pitch_m=.01,cap_m=.10)
        self.assertEqual(pitch,.01)
        points=[[x,0,0] for x in (-.65,-.58,-.54,.5,.59,.61)]
        np.testing.assert_allclose(fn(points),[.1,.08,.04,0.,.09,.1],atol=1e-6)

