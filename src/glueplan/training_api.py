"""Launch the registered-station solver in its own Python interpreter."""
import json
from pathlib import Path
import subprocess
import sys


def train_station(source, folder, *, passes=2, model_dir=None, cold=False, prior=None, resume=False):
    """Import, train and plan, writing an isolated result under folder.

    This blocking call needs the Windows training wheel installed in the worker's
    environment. Different vehicles can run sequentially in the same host.
    Use resume=True only for an interrupted job. Use a fresh folder for new jobs and one writer per station model library.
    """
    if sum([bool(cold), model_dir is not None, prior is not None]) > 1:
        raise ValueError("Choose one initialization mode")
    job = Path(folder).resolve()
    script = Path(__file__).parent / "_training" / "cold_station.py"
    cmd = [sys.executable, "-E", "-B", "-u", "-X", "utf8", str(script),
           str(Path(source).resolve()), str(job), "--passes", str(passes)]
    if cold:
        cmd.append("--cold")
    elif model_dir is not None:
        cmd.extend(["--model-dir", str(Path(model_dir).resolve())])
    elif prior is not None:
        cmd.extend(["--learn-from", str(Path(prior).resolve())])
    if resume:
        cmd.append("--resume")
    subprocess.run(cmd, check=True)
    return json.loads((job / "summary.json").read_bytes())
