"""Deterministic native-IK proposals for an original source dispensing segment.

Only kinematic proposals are generated here. Target-task motion is excluded from
the donor library. Full geometry and interpolation validation belongs to the
caller and every returned proposal carries that explicit pending state.
"""
from __future__ import annotations

from hashlib import file_digest, sha256
from importlib import import_module
from pathlib import Path
import json
import math
import sys
from source_contract import input_backend


CODE_WORKSPACE = Path(__file__).resolve().parents[2]
TOOLS = ('ECCO_0_50_NEW', 'ECCO_45_50_NEW', 'ECCO_75_50_NEW')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return sha256(text.encode('utf-8')).hexdigest()


class SourceModeGenerator:
    """Generate source-position candidates for any task, robot and F2 outlet.

    E1 follows a linear profile in source arc length. Both analytic shoulder
    families and bounded wrist equivalents enter a finite beam search. The beam
    checks native FK and continuity, leaving full collision tests to the caller.
    """

    def __init__(self, workspace=None, commands_file=None,
                 config_file=None, *, seed=20261120, point_spacing_m=.005,
                 beam_width=4):
        selected = input_backend().parents[1]
        self.workspace = selected if workspace is None else Path(workspace).resolve()
        if self.workspace != selected:
            raise ValueError('Mode-generation workspace differs from the selected station')
        station = self.workspace / 'realistic_station_20261104'
        backend = self.workspace / 'abb_planner_release/backend'
        code_station = CODE_WORKSPACE / 'realistic_station_20261104'
        code_backend = Path(__file__).resolve().parent
        for folder in reversed((code_backend, code_station, code_station/'.deps')):
            sys.path.insert(0, str(folder))
        self.native = import_module('kinematics')
        self.contract = import_module('source_contract')
        self.forward = import_module('analytic_spray_ik').AnalyticArm
        self.backward = import_module('backward_shoulder_ik').BackwardShoulder
        self.branch_ranker = import_module('bounded_ik_branches').rank_equivalent_branches
        self.np = self.native.np
        self.Rotation = self.native.Rotation
        data = backend / 'source_zero_data'
        self.commands_file = Path(commands_file) if commands_file else data/'command_blocks.json'
        self.config_file = Path(config_file) if config_file else data/'configuration.json'
        self.source_file = station/'source/source_station.json'
        self.source = read(self.source_file)
        self.tasks = {row['segment_id']: row for row in self.source['segments']}
        self.config = read(self.config_file)
        execution,_,_=self.contract.execution_robot_inputs()
        # Source configuration remains a reference dataset. Current execution
        # initial states and rail bounds come only from the explicit input.
        self.config={**self.config,
            'parks':{r:{'q':list(execution['robots'][r]['initial_q7'])}for r in execution['robot_ids']},
            'rail_bounds_m':{r:list(execution['robots'][r]['fixed_e1_interval_m'])for r in execution['robot_ids']}}
        self.commands = read(self.commands_file)
        self.seed = int(seed)
        if not math.isfinite(point_spacing_m) or point_spacing_m <= 0 or beam_width < 1:
            raise ValueError('Positive sampling distance and beam width are required')
        self.point_spacing_m = float(point_spacing_m)
        self.beam_width = int(beam_width)
        self._arms = {}
        self._donors = {}
        self.bindings = dict(source_sha256=digest(self.source_file),
            config_sha256=digest(self.config_file), commands_sha256=digest(self.commands_file),
            joint_model_sha256=digest(station/'cad/joint_model.json'),
            tool_mount_sha256=digest(station/'cad/tool_mount.json'),
            generation_code_sha256=digest(Path(__file__)),
            execution_configuration_sha256=digest(backend/'shared_rail_inputs/execution_robots.json'),
            point_spacing_m=self.point_spacing_m, seed=self.seed)
        # Imported source definitions may be shared in the research process.
        imported_source = Path(self.native.ROOT)/'source/source_station.json'
        if digest(imported_source) != self.bindings['source_sha256']:
            raise ValueError('Native kinematics imports a different source station')

    def arm(self, robot_id, tool_id):
        if robot_id not in self.config['parks'] or tool_id not in TOOLS:
            raise ValueError('Unknown configured robot or physical outlet')
        key = robot_id, tool_id
        if key not in self._arms:
            arm = self.contract.configure_arm(self.native.load_arm(robot_id, tool_id), robot_id)
            self._arms[key] = arm
        return self._arms[key]

    def points(self, task_id):
        source = self.np.asarray([n['xyz_m'] for n in self.tasks[task_id]['nodes']], dtype=float)
        points = [source[0].copy()]
        for start, end in zip(source, source[1:]):
            divisions = max(1, int(math.ceil(self.np.linalg.norm(end-start)/self.point_spacing_m)))
            points.extend(self.np.linspace(start, end, divisions+1)[1:])
        points = self.np.asarray(points)
        arclength = self.np.r_[0., self.np.cumsum(self.np.linalg.norm(self.np.diff(points, axis=0), axis=1))]
        progress = arclength/arclength[-1] if arclength[-1] else self.np.linspace(0., 1., len(points))
        return points, progress

    def donors(self, task_id, robot_id, tool_id, *, limit=12):
        """Rank other-task native poses by distance to this task's source points.

        The selected outlet is used consistently to compute TCP distances. The
        old outlet label is retained as provenance and contributes no score.
        No target task pose, repair edge or target-only joint curve is selected.
        """
        if task_id not in self.tasks or limit < 1:
            raise ValueError('An original task and a positive donor limit are required')
        key = task_id, robot_id, tool_id
        if key not in self._donors:
            arm = self.arm(robot_id, tool_id)
            targets, _ = self.points(task_id)
            seen, candidates, excluded = set(), [], []
            for assignment in self.commands['assignments']:
                if assignment['robot_id'] != robot_id:
                    continue
                cid = assignment['candidate_id']
                route = self.commands['routes'][cid]
                if assignment['seam_id'] == task_id or route.get('segment_id') == task_id:
                    excluded.append(cid)
                    continue
                for phase, motion in route['phases'].items():
                    for node, raw in enumerate(motion['q']):
                        q = self.np.asarray(raw, dtype=float)
                        signature = tuple(self.np.round(q, 10))
                        if signature in seen:
                            continue
                        seen.add(signature)
                        tcp = arm.process_point(q)[0]
                        distance = float(self.np.min(self.np.linalg.norm(targets-tcp, axis=1)))
                        candidates.append(dict(robot_id=robot_id, seam_id=assignment['seam_id'],
                            candidate_id=cid, source_phase=phase, source_knot=node,
                            q=q.tolist(), tool_rotation_world=arm.tool(q)[:3,:3].tolist(),
                            distance_to_source_m=distance, source_tool_symbol=route['tool_symbol']))
            candidates.sort(key=lambda row: (row['distance_to_source_m'], row['candidate_id'],
                                             row['source_phase'], row['source_knot']))
            self._donors[key] = dict(candidates=candidates,
                excluded_target_candidates=sorted(set(excluded)),
                filtered_library_sha256=fingerprint(candidates))
        entry = self._donors[key]
        return [dict(row, heldout_task_id=task_id,
                     excluded_target_candidates=entry['excluded_target_candidates'],
                     filtered_library_sha256=entry['filtered_library_sha256'])
                for row in entry['candidates'][:limit]]

    def orientation_offsets(self, *, samples=16, maximum_angle_rad=math.pi/6):
        """Return repeatable world-frame rotation vectors including identity.

        The menu is generated from its public seed and angle range. It has no
        target-specific successful angle or component direction stored in it.
        """
        if samples < 1 or not 0 <= maximum_angle_rad <= math.pi:
            raise ValueError('Invalid finite orientation menu')
        result = [self.np.zeros(3)]
        rng = self.np.random.default_rng(self.seed)
        directions = rng.normal(size=(samples-1, 3))
        if len(directions):
            directions /= self.np.linalg.norm(directions, axis=1)[:,None]
            magnitudes = maximum_angle_rad * ((self.np.arange(samples-1)+1)/(samples-1))
            result.extend(directions*magnitudes[:,None])
        return [row.tolist() for row in result]

    def generate(self, task_id, robot_id, tool_id, donor, orientation_offset,
                 rail_start, rail_end, *, max_step_rad=.35, branch_index=0):
        """Return a proposal or a structured kinematic failure for one mode."""
        if donor.get('seam_id') == task_id or donor.get('heldout_task_id') != task_id:
            raise ValueError('The donor must be an explicitly filtered other-task pose')
        if donor['robot_id'] != robot_id:
            raise ValueError('A donor joint state must belong to the selected robot')
        arm = self.arm(robot_id, tool_id)
        bounds = self.np.vstack((self.config['rail_bounds_m'][robot_id], arm.limits_rad))
        rails = self.np.asarray([rail_start, rail_end], dtype=float)
        offset = self.np.asarray(orientation_offset, dtype=float)
        if not self.np.isfinite(rails).all() or self.np.any(rails < bounds[0,0]) or self.np.any(rails > bounds[0,1]):
            raise ValueError('The E1 profile exceeds the fixed configured interval')
        if offset.shape != (3,) or not self.np.isfinite(offset).all() or max_step_rad <= 0:
            raise ValueError('A finite rotation vector and positive continuity bound are required')
        donor_q = self.np.asarray(donor['q'], dtype=float)
        rotation = self.Rotation.from_rotvec(offset).as_matrix() @ arm.tool(donor_q)[:3,:3]
        axis = rotation @ arm.spray_axis
        model_rotation = rotation @ arm.mount[:3,:3].T
        models = (self.forward(arm), self.backward(arm))
        phi = float(self.Rotation.from_matrix(model_rotation @ models[0].alignment(axis).as_matrix().T).as_rotvec() @ axis)
        points, progress = self.points(task_id)
        actual_rails = rail_start + progress*(rail_end-rail_start)
        metadata = dict(**self.bindings, task_id=task_id, robot_id=robot_id, tool_id=tool_id,
            donor={k:v for k,v in donor.items() if k != 'q'},
            orientation_offset_rotvec_rad=offset.tolist(), tool_rotation_world=rotation.tolist(),
            spray_axis_world=axis.tolist(), rail_start_m=float(rail_start), rail_end_m=float(rail_end),
            virtual_extension_m=.05, source_order_preserved=True,
            collision_verified=False, source_axis_constraint_applied=False)
        # Entries are (weighted joint variation, full path). Keeping alternatives
        # avoids allowing only the nearest wrist branch to define feasibility.
        beam = [(0., [])]
        scale = self.np.array([3., 1., 1., 1., .5, .5, .5])
        for index, (point, rail) in enumerate(zip(points, actual_rails)):
            choices = self.np.vstack([m.solve(point, axis, phi, [rail]) for m in models])
            if not len(choices):
                return dict(status='kinematic_failure', reason='no_analytic_IK',
                    point_index=index, source_progress=float(progress[index]), metadata=metadata)
            next_beam, seen = [], set()
            for cost, path in beam:
                previous = path[-1] if path else donor_q
                limit = None if not path else self.np.r_[self.np.inf, self.np.full(6,max_step_rad)]
                ranked = self.branch_ranker(choices, previous, bounds, weights=scale,
                    max_step=limit, max_results=self.beam_width)
                for q in ranked:
                    signature = tuple(self.np.round(q, 10))
                    if signature in seen:
                        continue
                    seen.add(signature)
                    position, realized_axis, _ = arm.process_point(q)
                    if self.np.linalg.norm(position-point) > 1e-8 or self.np.linalg.norm(realized_axis-axis) > 1e-8:
                        raise ArithmeticError('Native FK rejects an analytical position/orientation proposal')
                    variation = float(self.np.linalg.norm((q-previous)*scale))
                    next_beam.append((cost+variation,[*path,q]))
            if not next_beam:
                return dict(status='kinematic_failure', reason='continuity_limit',
                    point_index=index, source_progress=float(progress[index]), metadata=metadata)
            next_beam.sort(key=lambda row: row[0])
            beam = next_beam[:self.beam_width]
        if not 0 <= branch_index < len(beam):
            raise ValueError('Requested branch is absent from the finite beam')
        cost, path = beam[branch_index]
        errors = [float(self.np.linalg.norm(arm.process_point(q)[0]-p)) for q,p in zip(path,points)]
        identity = fingerprint(dict(metadata=metadata,q=[q.tolist() for q in path]))
        return dict(status='proposed', candidate_id=identity, q=[q.tolist() for q in path],
            targets_m=points.tolist(), source_progress=progress.tolist(),
            maximum_native_position_error_m=max(errors), joint_variation_cost=cost,
            verification_state='pending_full_geometry_and_interpolation', metadata=metadata)


def generate(task_id, robot_id, tool_id, donor, orientation_offset, rail_start,
             rail_end, *, generator=None, **kwargs):
    """Small functional entry point for the closed-loop controller."""
    generator = generator or SourceModeGenerator()
    return generator.generate(task_id,robot_id,tool_id,donor,orientation_offset,
                              rail_start,rail_end,**kwargs)
