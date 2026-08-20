#!/usr/bin/env python3
"""Canonical WikiText PPL scorer for CPU-reference and HTP-resident runs."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT.as_posix(), (ROOT / "src").as_posix()):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from scripts.validation import chunk128_ppl as _implementation


if __name__ == "__main__":
    _implementation.main()
