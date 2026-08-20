#!/usr/bin/env python3
"""Canonical CPU-decoder versus HTP-resident decoder comparator."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT.as_posix(), (ROOT / "src").as_posix()):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from scripts.validation import compare_decoder as _implementation


if __name__ == "__main__":
    raise SystemExit(
        _implementation.compare(_implementation.parser().parse_args())
    )
