"""Read-only access to experiment 09/10 helpers (never imported by patching).

Experiment 12 must not edit experiments 01-10; it puts their ``src`` dirs on
``sys.path`` and imports the reviewed helpers.  Everything here is a thin
re-export so the rest of dirkd has one place to look.
"""
from __future__ import annotations

import sys

from . import EXP09, EXP10

for _p in (str(EXP09 / "src"), str(EXP09), str(EXP10 / "src"), str(EXP10)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gfdata.unified_v2 import (  # noqa: E402
    PairSyncError,
    UnifiedV2Dataset,
    make_dataset_v2,
    rng_restore,
    rng_state,
    validate_pairing,
)

__all__ = [
    "PairSyncError", "UnifiedV2Dataset", "make_dataset_v2", "rng_restore",
    "rng_state", "validate_pairing",
]
