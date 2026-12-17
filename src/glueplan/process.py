"""Persistent JSONL process: one model binding per worker, no global app state."""
from collections import deque
from pathlib import Path
import json
import os
import queue
import subprocess
import sys
import threading
from uuid import uuid4


class BackendError(RuntimeError):
    def __init__(self, message, *, code="BACKEND_ERROR"):
        super().__init__(message)
        self.code = code


class BackendTimeout(BackendError):
    pass


class StationBackend:
    def __init__(self, station, results_dir, *, python_executable=None, dependency_paths=()):
        self.station = station
        self.results_dir = Path(results_dir).resolve()
        self.python = str(python_executable or sys.executable)
        self.dependency_paths = [str(Path(p).resolve()) for p in dependency_paths]
        if any(not Path(p).is_dir() for p in self.dependency_paths):
            raise BackendError("Explicit dependency_paths must be existing qualified runtime directories")
        self._process = None
        self._queue = queue.Queue()
        self._stderr = deque(maxlen=100)
        self._lock = threading.Lock()

    def start(self):
        if self._process is not None:
            if self._process.poll() is not None:
                raise BackendError("Worker exited; open a new Planner session. " + "".join(self._stderr))
            return
        base = Path(__file__).parent / "_engine/workspace/abb_planner_release/backend"
        env = dict(os.environ, ABB_READONLY_WORKSPACE=str(self.station.workspace),
                   PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        # Do not inherit a different app's station manifest or arbitrary Python imports.
        env.pop("ABB_STATION_MANIFEST", None)
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                             *self.dependency_paths])
        self.results_dir.mkdir(parents=True, exist_ok=True)
        command = [self.python, "-B", "-u", str(base / "worker.py"),
                   "--workspace", str(self.station.workspace), "--results-dir", str(self.results_dir)]
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, env=env, **kwargs)
        process = self._process
        def consume_output():
            for line in process.stdout:
                try:
                    self._queue.put(json.loads(line))
                except json.JSONDecodeError:
                    self._stderr.append("Non-protocol output: " + line[:2000])
            self._queue.put(None)
        def consume_error():
            for line in process.stderr:
                self._stderr.append(line[-4000:])
        threading.Thread(target=consume_output, daemon=True).start()
        threading.Thread(target=consume_error, daemon=True).start()

    def request(self, action, payload=None, *, progress=None, timeout_s=None):
        with self._lock:
            self.start()
            identity = uuid4().hex
            request = dict(payload or {}, action=action, id=identity)
            self._process.stdin.write(json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n")
            self._process.stdin.flush()
            import time
            deadline = None if timeout_s is None else time.monotonic() + timeout_s
            while True:
                remaining = None if deadline is None else max(0., deadline - time.monotonic())
                try:
                    row = self._queue.get(timeout=remaining)
                except queue.Empty:
                    self.close()
                    raise BackendTimeout("Worker timeout; process stopped. Saved checkpoints remain resumable.", code="TIMEOUT")
                if row is None:
                    raise BackendError("Worker ended before a result. " + "".join(self._stderr), code="WORKER_EXIT")
                if row.get("id") != identity:
                    raise BackendError("Worker response identity mismatch", code="PROTOCOL_ERROR")
                if row.get("event") == "progress":
                    if progress is not None:
                        progress(row["data"])
                    continue
                if row.get("ok") is not True:
                    error = row.get("error", {})
                    raise BackendError(error.get("message", "Worker rejected request"), code=error.get("code", "BACKEND_ERROR"))
                return row["data"]

    def close(self):
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        self._process = None
        self._queue = queue.Queue()

