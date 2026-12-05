# -*- coding: utf-8 -*-
"""Tests never write into the live mind folder (<repo>/state, which the cloud loop commits): unless a state
folder is named, the whole test session gets a temporary one that is removed at the end (05.12.2026: a plain
`pytest miko2` in a clone was overwriting state/mind.ckpt). Rollback: delete this file."""
import atexit
import os
import shutil
import tempfile

if not os.environ.get("MIKO_STATE_DIR"):
    _TMP = tempfile.mkdtemp(prefix="miko-test-state-")
    os.environ["MIKO_STATE_DIR"] = _TMP
    atexit.register(shutil.rmtree, _TMP, True)
