"""Stable, station-independent public interface; no CAD or GUI import on import."""
from .api import Planner, import_station, validate, allocate, plan, verify, export
from .station import StationInput, InputError
from .process import BackendError, BackendTimeout
from .air_shortcut import optimize_air_path, verification_sample_indices, remap_air_wait_nodes
from .air_graph import shortest_retained_air_path
from .candidates import GeometryCallbackError
from .timing_seed import project_timing_seed
from .slack_overlap import propose_slack_overlap_seeds,propose_joint_phase_seeds,propose_shared_wait_seeds

__version__ = "0.1.13.dev58"
__all__ = ["Planner", "StationInput", "InputError", "BackendError", "BackendTimeout",
           "import_station", "validate", "allocate", "plan", "verify", "export",
           "optimize_air_path", "verification_sample_indices", "remap_air_wait_nodes", "shortest_retained_air_path", "GeometryCallbackError",
           "project_timing_seed", "propose_slack_overlap_seeds", "propose_joint_phase_seeds", "propose_shared_wait_seeds"]
from .training_api import train_station
__all__.append("train_station")
