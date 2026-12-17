"""Read immutable normalized station inputs; safely unpack a ZIP when requested."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile


class InputError(ValueError):
    pass


def require_cold_inputs(station,results):
    """Exclude archived solutions even if the destination is empty."""
    if results.resolve().is_relative_to(station.root.resolve()):
        raise InputError("Keep the writable results outside the station package")
    backend=station.workspace / "abb_planner_release" / "backend"
    for subdir in ("paper_algorithm_inputs", "shared_verified_batches", "evidence_sources",
                   "paper_mode_feedback", "paper_air_feedback", "paper_closed_loop",
                   "paper_candidate_preparation"):
        for path in (backend / subdir).rglob("*"):
            if path.is_file() and path != backend / "paper_algorithm_inputs/scene_task_policy.json":
                raise InputError(f"Fresh planning excludes precomputed station inputs: {path.name}")


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                          parse_constant=lambda v: (_ for _ in ()).throw(InputError("Non-finite JSON: " + v)))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(str(exc)) from exc


def inside(root, reference):
    if not isinstance(reference, str) or not reference or Path(reference).is_absolute():
        raise InputError("Expected a nonempty relative station reference")
    path = (root / reference).resolve()
    if not path.is_relative_to(root.resolve()):
        raise InputError("Station reference escapes the package")
    return path


def candidate_identity(manifest_file, data):
    """Bind both the declared interface and the actual candidate input bytes."""
    manifest_file = Path(manifest_file)
    problem = inside(manifest_file.parent, data.get("problem_file"))
    try:
        manifest_bytes = manifest_file.read_bytes()
        problem_bytes = problem.read_bytes()
    except OSError as exc:
        raise InputError(str(exc)) from exc
    return sha256(b"glueplan_candidate_input/v2\0" + sha256(manifest_bytes).digest()
                  + sha256(problem_bytes).digest()).hexdigest()


@dataclass(frozen=True)
class StationInput:
    manifest_file: Path
    data: dict
    identity: str

    @property
    def backend(self):
        return self.data["backend"]

    @property
    def root(self):
        return self.manifest_file.parent

    @property
    def workspace(self):
        if self.backend != "abb_station":
            raise InputError("This station has no ABB geometry workspace")
        return inside(self.root, self.data["workspace_root"])

    def assert_unchanged(self):
        # ABB requests keep their existing finer-grained scenario/profile/asset
        # binding in the real engine. This additional guard is for candidates.
        if self.backend == "reachable_modes":
            if read_json(self.manifest_file) != self.data or candidate_identity(self.manifest_file, self.data) != self.identity:
                raise InputError("Candidate manifest/problem changed; import a new station and reallocate")

    def validate(self):
        if self.data.get("schema") != "glueplan_station/v1":
            raise InputError("Expected schema glueplan_station/v1")
        if self.backend not in ("abb_station", "reachable_modes"):
            raise InputError("Unsupported backend adapter: " + str(self.backend))
        if self.data.get("units") != {"length": "m", "angle": "rad", "time": "s"}:
            raise InputError("Explicit SI units m, rad, s are required")
        if self.backend == "abb_station":
            required = ("abb_planner_release/backend/shared_rail_inputs/input_manifest.json",
                        "abb_planner_release/backend/simulation_contract.json",
                        "realistic_station_20261104/source/source_station.json",
                        "realistic_station_20261104/cad/joint_model.json",
                        "realistic_station_20261104/cad/tool_mount.json",
                        "realistic_station_20261104/station_config.json")
            missing = [name for name in required if not inside(self.workspace, name).is_file()]
            if missing:
                raise InputError("Normalized ABB workspace is incomplete: " + ", ".join(missing))
        else:
            if not inside(self.root, self.data.get("problem_file")).is_file():
                raise InputError("Reachable-mode problem_file is missing")
            self.assert_unchanged()
        for row in self.data.get("files", []):
            path = inside(self.root, row["path"])
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != row.get("sha256"):
                raise InputError("Station asset hash mismatch: " + row["path"])
        return {"schema": "glueplan_input_validation/v1", "valid": True,
                "input_sha256": self.identity, "backend": self.backend,
                "geometry_verified": False, "controller_certified": False,
                "scope": "structure and declared file hashes; not route geometry"}


def import_station(source, *, extract_to=None, max_unpacked_bytes=20 * 1024**3, max_files=100000):
    source = Path(source).resolve()
    if source.suffix.lower() == ".zip":
        if extract_to is None:
            raise InputError("ZIP import requires an explicit extract_to directory")
        target = Path(extract_to).resolve()
        if target.exists() and any(target.iterdir()):
            raise InputError("Extract into a new or empty directory; existing station data is never overwritten")
        with zipfile.ZipFile(source) as archive:
            rows = archive.infolist()
            if len(rows) > max_files or sum(r.file_size for r in rows) > max_unpacked_bytes:
                raise InputError("Station ZIP exceeds configured file/size limits")
            names = set()
            for row in rows:
                name = row.filename.replace("\\", "/")
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or ":" in name or "\x00" in name:
                    raise InputError("Unsafe ZIP member: " + repr(name))
                if stat.S_ISLNK(row.external_attr >> 16):
                    raise InputError("Symbolic links are not permitted in station ZIPs")
                normalized = name.rstrip("/").casefold()
                if normalized in names:
                    raise InputError("Duplicate/case-colliding ZIP member: " + name)
                names.add(normalized)
                dest = (target / name).resolve()
                if not dest.is_relative_to(target):
                    raise InputError("Unsafe ZIP output")
            target.mkdir(parents=True, exist_ok=True)
            for row in rows:
                dest = target / row.filename.replace("\\", "/")
                if row.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(row) as src, dest.open("xb") as out:
                        import shutil
                        shutil.copyfileobj(src, out, 1024 * 1024)
        source = target
    elif source.suffix.lower() in (".rar", ".7z"):
        raise InputError("Normalize/extract RAR or 7z first; this SDK imports directories, JSON or ZIP")
    if source.is_dir():
        if not (source / "station.json").is_file() and (source / "realistic_station_20261104/station_config.json").is_file():
            # Explicitly selected existing normalized data; no copying of its
            # CAD and no write to the application's input directory.
            data = {"schema": "glueplan_station/v1", "backend": "abb_station",
                    "units": {"length": "m", "angle": "rad", "time": "s"},
                    "workspace_root": source.name}
            identity = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            station = StationInput(source.parent / "_in_memory_sdk_station.json", data, identity)
            station.validate()
            return station
        source = source / "station.json"
    data = read_json(source)
    if not isinstance(data, dict):
        raise InputError("Station manifest must be a JSON object")
    identity = (candidate_identity(source, data) if data.get("backend") == "reachable_modes"
                else sha256(source.read_bytes()).hexdigest())
    station = StationInput(source, data, identity)
    station.validate()
    return station

