#!/usr/bin/env python3
"""Canonical builder and verifier for the unified HTP custom-op adapter."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT.as_posix(), (ROOT / "src").as_posix()):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from scripts.runtime import htp_adapter as _implementation


if __name__ == "__main__":
    arguments = _implementation.parser().parse_args()
    arguments.func(arguments)
