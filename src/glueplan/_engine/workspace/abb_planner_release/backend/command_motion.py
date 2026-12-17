"""Explicit offline source-command-reference probe.

The original RAPID point sequence is the requested virtual TCP path. PVC
distance is recorded for review. This adapter reuses the existing full-body
geometry search and does not confer controller or deposition calibration.
"""

from copy import deepcopy

from motion import MotionPlanner, densify, line_gap, np


class CommandReferencePlanner(MotionPlanner):
    reference_basis = "unaltered_RAPID_command_coordinates_in_declared_vehicle_frame"

    def __init__(self, *, shared=None):
        if shared is None:
            super().__init__()
        else:
            if not isinstance(shared, MotionPlanner) or getattr(shared, "reference_points", None) is not None:
                raise ValueError("Shared geometry must belong to an idle source motion planner.")
            self.__dict__.update(shared.__dict__)
        self.reference_points = None

    def strip_gap(self, point):
        if self.reference_points is None:
            raise RuntimeError("A source-command-reference probe must select a segment first.")
        return line_gap(point, self.reference_points)

    def make_mode(self, segment, robot_id, *, depth=0, window_only=False, progress=lambda _: None):
        if self.reference_points is not None:
            raise RuntimeError("A source-command-reference planner cannot run concurrent probes.")
        if segment.get("supplementary"):
            return MotionPlanner.make_mode(
                self, segment, robot_id, depth=depth, window_only=window_only, progress=progress,
            )
        nodes = segment["nodes"]
        tools = {node.get("tool_symbol") for node in nodes}
        if (segment.get("contains_move_inside_on_off") or None in tools
                or len(tools) != 1 or len(nodes) < 2):
            raise ValueError("The probe requires one unambiguous original DispL block and one source tool.")
        points = densify([node["xyz_m"] for node in nodes], step=.010)
        if len(points) < 2 or np.linalg.norm(np.diff(points, axis=0), axis=1).sum() <= 0:
            raise ValueError("The source-command path must have positive length.")
        # Keep the existing PVC metric available, including a result that exceeds
        # the earlier display-quality threshold.
        pvc_available = getattr(self, 'overlay', None) is not None
        pvc = [MotionPlanner.strip_gap(self, point) for point in points] if pvc_available else None
        self.reference_points = points
        try:
            route, detail = super().make_mode(
                deepcopy(segment), robot_id, depth=depth, window_only=window_only, progress=progress,
            )
        finally:
            self.reference_points = None
        provenance = {
            "reference_basis": self.reference_basis,
            "reference_transform_applied": False,
            "maximum_source_overlay_gap_m": max(pvc) if pvc_available else None,
            "median_source_overlay_gap_m": float(np.median(pvc)) if pvc_available else None,
            "PVC_distance_available": pvc_available,
            "PVC_distance_role": "diagnostic_only_in_explicit_source_command_probe",
            "controller_qualification": False,
            "deposition_calibration_verified": False,
            "virtual_process_offset_m": .05,
            "external_warning_clearance_m": self.cfg["warning_clearance_m"],
            "geometry_scope": "full source vehicle and closed doors, full nozzle, robot hulls and parked peers",
            "orientation_scope": "existing explicitly named CAD/RAPID spray-axis hypotheses",
        }
        detail = {**detail, **provenance}
        if route is not None:
            route = {**route, **provenance}
        return route, detail
