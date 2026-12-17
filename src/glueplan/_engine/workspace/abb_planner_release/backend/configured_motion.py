"""Explicit user simulation limits and complete source ON/OFF task semantics.

The original motion, command-reference, kinematics and geometry modules remain
unchanged. Enlarged simulated rail bounds do not alter FK at any given q.
"""

from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from math import isfinite
from threading import Lock

from command_motion import CommandReferencePlanner
from motion import MotionPlanner
from source_interval_metadata import normalized_interval


_SEARCH_LOCK = Lock()


@contextmanager
def configured_arms(bounds_by_robot):
    """Scope the injected bound loader to one serialized original motion call."""
    import motion

    if not _SEARCH_LOCK.acquire(blocking=False):
        raise RuntimeError('A configured source-motion search is already active.')
    original = motion.load_arm

    def load(robot_id, *args, **kwargs):
        from source_contract import configure_arm

        arm = original(robot_id, *args, **kwargs)
        if robot_id not in bounds_by_robot:
            raise ValueError('Missing configured simulation rail bounds: ' + robot_id)
        return replace(configure_arm(arm, robot_id), rail_bounds=tuple(bounds_by_robot[robot_id]))

    motion.load_arm = load
    try:
        yield
    finally:
        motion.load_arm = original
        _SEARCH_LOCK.release()


class ConfiguredMotionPlanner(CommandReferencePlanner):
    def __init__(self, *, shared, process_reference, bounds_by_robot, contract_id):
        if process_reference not in ('source_command', 'pvc_surface'):
            raise ValueError('Unknown configured source process reference.')
        if process_reference == 'pvc_surface' and getattr(shared, 'overlay', None) is None:
            raise ValueError('PVC surface reference requires an explicitly registered process-surface mesh.')
        for robot, bounds in bounds_by_robot.items():
            if (len(bounds) != 2 or not all(isfinite(x) for x in bounds) or bounds[0] >= bounds[1]):
                raise ValueError('Invalid configured simulation rail bounds: ' + robot)
        super().__init__(shared=shared)
        self.process_reference = process_reference
        self.bounds_by_robot = {r: tuple(b) for r, b in bounds_by_robot.items()}
        self.contract_id = contract_id

    def strip_gap(self, point):
        if self.process_reference == 'source_command':
            return CommandReferencePlanner.strip_gap(self, point)
        return MotionPlanner.strip_gap(self, point)

    def make_mode(self, segment, robot_id, *, depth=0, window_only=False, tool_symbol=None, progress=lambda _: None):
        from kinematics import ROOT
        from source_contract import selectable_tools

        original_move_flag = bool(segment.get('contains_move_inside_on_off'))
        original_tool = segment['nodes'][0].get('tool_symbol')
        configured, recovered = (normalized_interval(segment, self.source, ROOT.parent)
                                 if self.process_reference == 'source_command' else (segment, []))
        selected_tool = tool_symbol or original_tool
        if selected_tool not in selectable_tools(original_tool, self.process_reference):
            raise ValueError('Selected outlet is not permitted by the current source simulation contract.')
        if self.process_reference == 'source_command' and original_move_flag:
            # This field was our earlier classifier; every original node,
            # orientation, tool and source command remains in the task.
            configured = copy(configured)
            configured['contains_move_inside_on_off'] = False
        if selected_tool != original_tool:
            configured = {**configured, 'nodes': [{**node, 'tool_symbol': selected_tool} for node in configured['nodes']]}
        with configured_arms(self.bounds_by_robot):
            method = (CommandReferencePlanner.make_mode if self.process_reference == 'source_command'
                      else MotionPlanner.make_mode)
            route, detail = method(self, configured, robot_id, depth=depth,
                                   window_only=window_only, progress=progress)
        provenance = {'simulation_contract_id': self.contract_id,
            'planning_e1_bounds_m': list(self.bounds_by_robot[robot_id]),
            'rail_bounds_scope': 'user_authorized_simulation_not_site_stroke',
            'source_contains_move_inside_on_off': original_move_flag,
            'whole_on_off_sequence_including_move_l': self.process_reference == 'source_command',
            'source_nodes_preserved': True, 'source_node_geometry_preserved': True,
            'source_tool_symbol': original_tool, 'selected_tool_symbol': selected_tool,
            'resolved_move_l_tool_metadata': recovered,
            'frame_interpretation': 'TXT base_zero_from_workpiece rigid inverse',
            'legacy_pose_evidence_compatible': False}
        detail = {**detail, **provenance}
        if route is not None:
            route = {**route, **provenance}
        return route, detail
