"""Build one Windows x64 training wheel from the tracked SDK and research sources."""
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def write(file, text):
    file.write_text(text, encoding="utf8", newline="\n")


def main():
    if sys.platform != "win32" or platform.machine().upper() != "AMD64" or sys.maxsize < 2**32:
        raise SystemExit("Build with x64 CPython on x64 Windows")
    research = Path(__file__).resolve().parent
    base = research.parent / "glueplan_sdk-0.1.13.dev45-source.zip"
    if hashlib.sha256(base.read_bytes()).hexdigest() != "86a52283e2d1948fce4bac1ddd76197633db2681c84968f416fc03de77cbec84":
        raise ValueError("Unexpected base archive")
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        with ZipFile(base) as archive:
            archive.extractall(root)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                        str(research / "dev50-recovery.patch")], cwd=root, check=True)
        sdk = root / "src/glueplan"
        dst = sdk / "_training"
        dst.mkdir()
        write(dst / "__init__.py", "")
        for n in ("aperture", "bridge_local", "cold_station", "offsets", "passage", "prefix",
                  "rail_adaptation", "recovery_transfer", "end_recovery",
                  "simultaneous", "static_screen", "station_learning", "stroke_repair",
                  "transfers", "window_batch"):
            shutil.copyfile(research / (n + ".py"), dst / (n + ".py"))
        shutil.copyfile(research / "training_api.py", sdk / "training_api.py")
        subprocess.run(["zig", "cc", "-shared", "-O3", "-o", "separation.dll",
                        str(research / "separation.c")], cwd=dst, check=True)
        init = sdk / "__init__.py"
        write(init, init.read_text("utf8").replace("0.1.13.dev50", "0.1.13.dev57").rstrip()
              + '\nfrom .training_api import train_station\n__all__.append("train_station")\n')
        config = root / "pyproject.toml"
        text = config.read_text("utf8").replace("0.1.13.dev50", "0.1.13.dev57")
        text = text.replace('dependencies = []', 'dependencies = ["numpy>=1.26,<3", "scipy>=1.11,<2", "python-fcl>=0.7,<0.8", "ortools>=9.10,<10"]')
        text = text.replace('glueplan = ["_engine/', 'glueplan = ["_training/separation.dll", "_engine/')
        write(config, text)
        write(root / "README.md", (research / "README.md").read_text("utf8"))
        write(root / "setup.cfg", "[bdist_wheel]\nplat_name = win_amd64\n")
        subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir",
                        str(research.parent / "dist")], cwd=root, check=True)
        wheel = research.parent / "dist/glueplan_sdk-0.1.13.dev57-py3-none-win_amd64.whl"
        with ZipFile(wheel) as package:
            assert package.read("glueplan/_training/separation.dll") == (dst / "separation.dll").read_bytes()
            assert package.read("glueplan/training_api.py") == (research / "training_api.py").read_bytes()
        print(hashlib.sha256(wheel.read_bytes()).hexdigest(), wheel)


if __name__ == "__main__":
    main()
