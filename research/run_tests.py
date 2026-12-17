"""Run the research suite with the runtime installed by the selected wheel."""
from pathlib import Path
import sys
import unittest

import glueplan

if __name__ == "__main__":
    sdk = Path(glueplan.__file__).resolve().parent
    sys.path[:0] = [str(sdk / "_training"), str(sdk)]
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent))
    result = unittest.TextTestRunner().run(suite)
    sys.exit(not result.wasSuccessful())
