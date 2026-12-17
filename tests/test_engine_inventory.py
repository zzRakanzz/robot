"""Test source and installed wheel against the same engine inventory."""
import hashlib
import json
from pathlib import Path
import unittest

import glueplan


class EngineInventory(unittest.TestCase):
    def test_version_and_engine_files_match_the_installed_solver(self):
        package = Path(glueplan.__file__).resolve().parent
        folder = package / "_engine"
        manifest = folder / "source_manifest.json"
        data = json.loads(manifest.read_bytes())
        self.assertEqual(data["sdk_version"], glueplan.__version__)
        self.assertEqual(data["sdk_algorithm_version"], glueplan.__version__)
        declared = {row["path"]: row["sha256"] for row in data["files"]}
        self.assertEqual(len(declared), len(data["files"]))
        actual = {
            "src/glueplan/" + file.relative_to(package).as_posix():
                hashlib.sha256(file.read_bytes()).hexdigest()
            for file in folder.rglob("*")
            if file.is_file() and file != manifest and "__pycache__" not in file.parts
        }
        self.assertEqual(set(declared), set(actual))
        for key, digest in declared.items():
            self.assertEqual(actual[key], digest, key)
