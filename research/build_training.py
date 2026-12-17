"""Build the x64 Windows SDK from the checked out runtime sources."""
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

def main():
    if sys.platform != "win32" or platform.machine().upper() != "AMD64" or sys.maxsize < 2**32:
        raise SystemExit("Build with x64 CPython on x64 Windows")
    repo = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("pyproject.toml", "README.md", "setup.cfg", "THIRD_PARTY_NOTICES.md"):
            shutil.copyfile(repo / name, root / name)
        shutil.copytree(repo / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        dst = root / "src/glueplan/_training"
        subprocess.run(["zig", "cc", "-shared", "-O3", "-o", "separation.dll", "separation.c"],
                       cwd=dst, check=True)
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation",
                        "--outdir", str(repo / "dist")], cwd=root, check=True)

if __name__ == "__main__":
    main()
