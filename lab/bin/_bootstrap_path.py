"""
_bootstrap_path
===============

Tiny helper imported first by every script in bin/ so that ``import lab`` works
no matter where you launch from. Running a file directly puts that file's folder
(bin/) on sys.path, not the project root — so we add the project root here.
"""

import os
import sys

# bin/ -> project root is one level up.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
