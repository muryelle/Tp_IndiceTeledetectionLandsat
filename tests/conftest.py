# -*- coding: utf-8 -*-
"""Configuration pytest : initialise l'environnement PROJ/GDAL/DLLs avant l'import des modules géospatiaux."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts  # noqa: F401, E402
