"""Current workcell parameters and component-level initial-state evidence.

Four independent carriage travel domains come from the current scene inputs.
Unchanged initial physical poses can retain their geometry observations while
travel-domain constraints are recomputed from the active parameters.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from source_station_profile import SourceStationProfile
from shared_rail_station_profile import SharedRailStationProfile
from source_contract import input_backend


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


class StationScenario:
    def __init__(self, profile, numeric_limits, source_profile=None, initial_evidence=None, physical_inputs=None, profile_construction=None):
        self.profile = profile
        self.robot_ids=profile.robot_ids
        self.source_profile = source_profile or profile
        self.initial_evidence = deepcopy(initial_evidence)
        self.initial_geometry_verified = initial_evidence is not None
        self.profile_construction = deepcopy(profile_construction)
        self.numeric_limits = deepcopy(numeric_limits)
        record = {"schema": "source_initial_product_scenario/v3", "planning_profile_id": profile.profile_id,
                  "source_profile_id": self.source_profile.profile_id,
                  "physical_inputs": deepcopy(physical_inputs),
                  "numeric_limits": self.numeric_limits,
                  "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        self.scenario_id = hashlib.sha256(canonical(record)).hexdigest()
        self.record = record

    @classmethod
    def load(cls, numeric_limits, directory=None, *, physical_inputs=None):
        folder = Path(directory) if directory is not None else input_backend()/"scenario_inputs"
        shared = folder.parent / "shared_rail_inputs"
        manifest = json.loads((shared / "input_manifest.json").read_text("utf-8"))
        inputs = {}
        for role, record in manifest["files"].items():
            path = (shared / record["file"]).resolve()
            if not path.is_relative_to(input_backend().parents[1]) or hashlib.sha256(path.read_bytes()).hexdigest()!=record["sha256"]:
                raise ValueError("工站输入引用或SHA不匹配。")
            inputs[role] = path
        if manifest.get('schema')!='fixed_abb_execution_product_inputs/v1':
            raise ValueError('Explicit execution robot input manifest required')
        profile = SourceStationProfile.from_profile_file(inputs['source_profile_json'])
        active = SharedRailStationProfile.from_files(**inputs)
        construction = None
        cache = shared / 'profile.json'
        if (profile.to_dict()['schema'] == 'source_station_profile/v2' and cache.is_file()
                and manifest.get('constructed_profile_id')):
            active, construction = active.reuse_equivalent_construction(cache, manifest['constructed_profile_id'])
        if active.to_dict()["source_profile_id"] != profile.profile_id:
            raise ValueError("当前工站与源坐标关系不匹配。")
        if physical_inputs is None:
            from route_reuse_components import physical_components
            physical_inputs=physical_components(input_backend().parents[1]/'realistic_station_20261104')
        evidence = cls.load_initial_evidence(active, folder.parent / "shared_initial_evidence", physical_inputs)
        return cls(active, numeric_limits, source_profile=profile, initial_evidence=evidence,physical_inputs=physical_inputs,profile_construction=construction)

    @staticmethod
    def load_initial_evidence(profile, folder, physical_inputs):
        robot_ids=profile.robot_ids
        binding_path=folder/'geometry_binding.json'
        if not binding_path.exists():return None
        binding=json.loads(binding_path.read_text('utf-8'))
        if binding.get('physical_components')!=physical_inputs:return None
        manifest = json.loads((folder / "input_manifest.json").read_text("utf-8"))
        if binding.get('evidence_manifest_sha256')!=hashlib.sha256((folder/'input_manifest.json').read_bytes()).hexdigest():
            return None
        source_profile = json.loads((folder / "physical_profile.json").read_text("utf-8"))
        current = profile.to_dict()
        if set(source_profile["robots"])!=set(robot_ids):return None
        if (source_profile["source_profile_id"] != current["source_profile_id"]
                or source_profile["source_evidence_sha256"] != current["source_evidence_sha256"]):
            return None
        physical_fields = ("world_from_base_zero_m", "e1_world_displacement_per_m", "initial_q7", "source_initial_tool_symbol")
        if any(source_profile["robots"][r][k] != current["robots"][r][k]
               for r in robot_ids for k in physical_fields):
            return None
        if not profile.check_initials()["kinematic_shared_rail_constraints_passed"]:
            return None
        docs = {}
        for name, record in manifest["files"].items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("初态净距证据SHA不匹配。")
            docs[name] = json.loads(path.read_text("utf-8-sig"))
        result, audit, registration = (docs[n] for n in ("result.json", "independent_terminal_audit.json", "registration.json"))
        if (audit.get("passed") is not True or audit.get("source_and_runtime_unchanged") is not True
                or audit.get("result_sha256") != manifest["files"]["result.json"]["sha256"]
                or any(d.get("profile_id") != source_profile["profile_id"] for d in (result, audit, registration))
                or result.get("all_four_initial_poses_passed") is not True or result.get("all_six_pairs_passed") is not True
                or result.get("complete_route_verified") is not False or registration.get("source_files_verified") != 573
                or registration.get("threshold_m") != {"body": .001, "self": .001, "pair": .007}):
            raise ValueError("初态独立复核记录不完整。")
        pairs = set()
        expected_pairs = {tuple(sorted((a,b)))for i,a in enumerate(robot_ids)for b in robot_ids[i+1:]}
        for pair in result["pairs"]:
            key = tuple(sorted(pair["robots"]))
            values = [pair["lower_bound_ab_m"], pair["lower_bound_ba_m"]]
            if key not in expected_pairs or key in pairs or not pair["passed"] or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < .007 for v in values):
                raise ValueError("初态六对机器人复核不完整。")
            pairs.add(key)
        if pairs != expected_pairs:
            raise ValueError("初态需要全部六对机器人。")
        minima = {"body": [], "self": [], "pair": []}
        for rid in robot_ids:
            obs = docs[rid + "_initial.json"]
            if (obs["robot_id"] != rid or tuple(obs["q7"]) != profile.initial_q7(rid)
                    or obs["tool_id"] != profile.to_dict()["robots"][rid]["source_initial_tool_symbol"]
                    or not obs["passed"] or not obs["observation"]["within_limits"]
                    or manifest["files"][rid + "_initial.json"]["sha256"] != result["observation_files"][rid]):
                raise ValueError("初态观察与选定七轴姿态、工具不一致。")
            observation = obs["observation"]
            for channel, threshold in (("body", .001), ("self", .001), ("pair", .007)):
                value = observation["clearances_m"][channel]
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < threshold:
                    raise ValueError("初态净距不足。")
                minima[channel].append(value)
            detail = observation["details"]
            def above(value, threshold):
                return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= threshold
            expected_self = {":".join(pair) for pair in detail["self_pair_contract"]["allowed_pairs"]}
            if (len(detail["body_scenarios"]) != 3 or {r["shift_m"] for r in detail["body_scenarios"]} != {-.001, 0., .001}
                    or any(not above(r["gap_m"], .001) for r in detail["body_scenarios"])
                    or not detail["self_pair_menu_complete"] or len(detail["self_pair_lower_bounds_m"]) != 52
                    or set(detail["self_pair_lower_bounds_m"]) != expected_self
                    or any(not above(v, .001) for v in detail["self_pair_lower_bounds_m"].values())
                    or set(detail["pair_lower_bounds_m"]) != set(robot_ids) - {rid}
                    or any(not above(v, .007) for v in detail["pair_lower_bounds_m"].values())):
                raise ValueError("初态车身偏移、自碰或对手机器人菜单缺失。")
        return {"schema": "shared_initial_geometry_scope/v1", "profile_id": profile.profile_id,
                "source_profile_id": source_profile["profile_id"],
                "physical_initial_evidence_reused": True,
                "reuse_scope": "same four physical q7/tool/base/CAD; independent travel bounds recomputed",
                "result_sha256": manifest["files"]["result.json"]["sha256"],
                "independent_audit_sha256": manifest["files"]["independent_terminal_audit.json"]["sha256"],
                "scope": "only selected four initial poses, three vehicle offsets and six robot pairs",
                "source_files_verified": 573, "minimum_lower_bounds_m": {k: min(v) for k, v in minima.items()},
                "complete_route_verified": False, "rail_structure_geometry_verified": False,
                "real_controller_home_observed": False}

    def parks(self, original):
        data=self.profile.to_dict();out={}
        for rid in self.robot_ids:
            row=data['robots'][rid]
            out[rid]=deepcopy(original[rid])if rid in original else{}
            out[rid].update(q=list(self.profile.initial_q7(rid)),
                source_q=deepcopy(row['source_reference_initial_q7']),
                initialization_scope='explicit execution input; source reference is separate and may be absent',
                geometry_verified_for_current_initial=self.initial_geometry_verified)
        return out

    def bounds(self):
        return {rid: self.profile.rail_interval(rid) for rid in self.robot_ids}

    def context(self):
        data = self.profile.to_dict()
        return {"scenario_id": self.scenario_id, "source_profile_id": self.source_profile.profile_id,
                "planning_profile_id": self.profile.profile_id,
                "initial_geometry_verified": self.initial_geometry_verified, "new_route_verified_count": 0,
                "initial_geometry_scope": deepcopy(self.initial_evidence),
                "initial_scope": "explicit_execution_input_with_per_robot_provenance",
                "profile_construction": deepcopy(self.profile_construction),
                "vehicle_X_length_m": data["raw_vehicle_X_length_m"],
                "fixed_rail_bounds_m": {r: list(self.profile.rail_interval(r)) for r in self.robot_ids},
                "initial_q7": {r: list(self.profile.initial_q7(r)) for r in self.robot_ids},
                "source_reference_initial_q7": {r: deepcopy(data["robots"][r]["source_reference_initial_q7"]) for r in self.robot_ids},
                "source_tools": {r: data["robots"][r]["source_initial_tool_symbol"] for r in self.robot_ids},
                "rail_topology": data["rail_topology"],
                "travel_boundary_semantics": "carriage_center_no_BASE_deduction",
                "rail_groups": deepcopy(data["rail_groups"]),
                "disconnected_gaps": deepcopy(data["disconnected_gaps"]),
                "travel_domains_source": data["travel_domains_source"],
                "rail_endpoint_status": deepcopy(data["rail_endpoint_status"]),
                "shared_rails": deepcopy(data["rails"]),
                "shared_rail_constraint_inputs": self.constraint_inputs(),
                "rail_metric_status": "累计轨移由本次任务序列和直接转场计算",
                "rail_metrics": None, "historical_161_route_authority": False,
                "history_note": "不变的沿胶和转场几何按段复用，当前行程和共同时间表分别计算"}

    def assert_request(self, request):
        action = request.get("action")
        if action == "catalog" and request.get("scenario_id") is None:
            return
        if request.get("scenario_id") != self.scenario_id:
            raise ValueError("初始站位或行程配置已改变，请重新读取场景并分配；旧批次已失效。")
        if action in ("cross_allocate", "cross_plan", "cross_playback", "four_glue_excerpt"):
            raise ValueError("该按钮属于旧初态的历史时间表，本次源站位不能复用；请在原版查看历史对照。")

    def require_initial_geometry(self, station):
        if not self.initial_geometry_verified or not station.park_valid or getattr(station, "scenario_initial_proof_id", None) != self.scenario_id:
            raise ValueError("当前初态净距尚未确认；可继续构建任务可达候选，执行前需补齐初态连接。")

    def attach_result(self, result):
        if isinstance(result, dict):
            result["scenario_id"] = self.scenario_id
            result["source_profile_id"] = self.source_profile.profile_id
            result["planning_profile_id"] = self.profile.profile_id
            result["scenario_initial_geometry_verified"] = self.initial_geometry_verified
            result["initial_geometry_scope"] = deepcopy(self.initial_evidence)
            result["shared_rail_constraint_inputs"] = self.constraint_inputs()
            result["shared_rail_allocation_scope"] = "independent fixed carriage-centre bounds; task eligibility precedes assignment; moving-arm interference enters scheduling"
        return result

    def decorate_catalog(self, catalog):
        out = deepcopy(catalog)
        out["station_scenario"] = self.context()
        out["source_station_profile"] = self.source_profile.to_dict()
        out["active_station_profile"] = self.profile.to_dict()
        out["scenario_id"] = self.scenario_id
        out["source_profile_id"] = self.source_profile.profile_id
        out["planning_profile_id"] = self.profile.profile_id
        # Historical providers remain on disk for independent history review,
        # but cannot become new-state allocation/verification/playback outputs.
        out["cross_side_variants_by_profile"] = {}
        out["cross_side_rail_bounds_by_profile"] = {}
        out["cross_side_profile_configs"] = {}
        out["four_glue_excerpt_ready"] = False
        out["warning_fixture"] = None
        out["cooperative_planning_algorithms"] = [dict(row, enabled=False) if row["id"] == "cross_side_reachability" else row
                                                  for row in out.get("cooperative_planning_algorithms", [])]
        out["constraints"].update(rail_limits_source=self.profile.to_dict()["travel_domains_source"],
            planning_e1_bounds_by_robot={r: list(self.profile.rail_interval(r)) for r in self.robot_ids},
            park_verified=self.initial_geometry_verified, source_reference_initial=True, shared_rails=deepcopy(self.profile.to_dict()["rails"]),
            shared_rail_constraint_inputs=self.constraint_inputs())
        out["constraints"]["rail_endpoint_status"]=deepcopy(self.profile.to_dict()["rail_endpoint_status"])
        for row in out["robots"]:
            rid = row["robot_id"]
            row.update(e1_bounds_m=list(self.profile.rail_interval(rid)),
                       planning_e1_bounds_m=list(self.profile.rail_interval(rid)),
                       park_q=list(self.profile.initial_q7(rid)))
            row["shared_rail_id"] = self.profile.to_dict()["robots"][rid]["shared_rail_id"]
        frames = out.get("source_frame_definition", {})
        for row in frames.get("robots", []):
            rid = row["robot_id"]
            row.update(planning_e1_bounds_m=list(self.profile.rail_interval(rid)),
                       runtime_park_q=list(self.profile.initial_q7(rid)))
        return out

    def rail_metrics(self, robot_id, q7, time_s, **kwargs):
        return self.profile.evaluate_commands(robot_id, q7, time_s, **kwargs)

    def constraint_inputs(self):
        data = self.profile.to_dict()
        return {"schema": "shared_rail_planning_constraint_inputs/v1", "profile_id": self.profile.profile_id,
                "rails": deepcopy(data["rails"]), "robots": {r: {k: deepcopy(data["robots"][r][k]) for k in (
                    "shared_rail_id", "fixed_rail_interval_m", "center_world_X_bounds_m", "world_from_base_zero_m")}
                    for r in self.robot_ids}, "whole_batch_fixed": True,
                "rail_topology": data["rail_topology"], "cross_partition_motion_allowed": False,
                "check_original_node_union_continuously": True,
                "model_assumptions": deepcopy(data["model_assumptions"]), "joint_geometry_verified": False}

    def screening_constraint_inputs(self, robot_id, e1):
        row = self.profile.to_dict()["robots"][robot_id]
        center = row["world_from_base_zero_m"][0][3] + row["e1_world_displacement_per_m"][0]*e1
        return {"shared_rail_id": row["shared_rail_id"], "screening_base_center_world_X_m": center,
                "screening_occupied_world_X_m": [center + x for x in row["occupied_world_X_offsets_m"]],
                "shared_rail_profile_id": self.profile.profile_id, "moving_robot_interference_pending": True}

    def check_complete_plan(self, summary, full_trajectories):
        """Apply independent travel limits to every original motion interval.

        Body, tool, self and moving-arm interference are planned separately.
        """
        assignments = {r["seam_id"]: r for r in summary["assignments"] if r["status"] == "certified"}
        blocks = {r: [] for r in self.robot_ids}
        for trajectory in full_trajectories:
            row = assignments[trajectory["seam_id"]]
            rid = row["robot_id"]
            if rid != trajectory["robot_id"]:
                raise ValueError("轨迹与当前分配机械臂不一致。")
            cursor = row["start_s"]
            for phase in trajectory["phases"]:
                samples = phase["samples"]
                if not samples or samples[0]["phase_time_s"] != 0:
                    raise ValueError("轨道行程检查需要全部原始阶段节点。")
                times = [cursor + sample["phase_time_s"] for sample in samples]
                blocks[rid].append((times, [sample["q"] for sample in samples]))
                cursor = times[-1]
            if abs(cursor - row["end_s"]) > 1e-7:
                raise ValueError("阶段原时钟与共同时间表不一致。")
        commands = {}
        for rid in self.robot_ids:
            q = [list(self.profile.initial_q7(rid))]
            times = [0.]
            for bt, bq in sorted(blocks[rid], key=lambda x: x[0][0]):
                if bt[0] < times[-1] or bq[0] != q[-1]:
                    raise ValueError("同臂阶段重叠或关胶连接不连续，需补齐实际转场。")
                if bt[0] > times[-1]:
                    times.append(bt[0]); q.append(q[-1][:])
                times.extend(bt); q.extend(deepcopy(bq))
            commands[rid] = {"q7": q, "time_s": times}
        check = self.profile.check_trajectories(commands)
        if not check["kinematic_shared_rail_constraints_passed"]:
            raise ValueError("轨迹超出执行机械臂的独立行程区间，必须更改执行方式或任务归属。")
        return check
