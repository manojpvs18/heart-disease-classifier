"""
conftest.py
=============
Ensures the `src/` layout package is importable during test collection
without requiring an editable install (though `pip install -e .` is the
recommended approach — see requirements-dev.txt / CI workflow).
"""

import os
import sys

SRC_PATH = os.path.join(os.path.dirname(__file__), "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)
