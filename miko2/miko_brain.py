#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""miko_brain.py -- shim at the miko2 root (lane K1).

Two consumers look for MikoBrain here rather than inside the package:
M1's size ladder (tests_m1/box/size_ladder.py imports `miko_brain` or `brain`
with miko2/ on sys.path) and M1's scar-integration hook. The real module is
alma_lang/miko_brain.py; this file only re-exports it.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from alma_lang.miko_brain import DoorError, MikoBrain  # noqa: F401,E402
