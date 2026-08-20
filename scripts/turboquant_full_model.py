#!/usr/bin/env python3
"""Canonical full-model launcher.

``htp-resident`` is the default run profile. Historical and experimental
backend combinations remain available through explicit backend flags.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT.as_posix(), (ROOT / "src").as_posix()):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from turboquant_qnn.runtime.profiles import RUNTIME_PROFILES, normalize_runtime_argv

from scripts.runtime import full_model as _implementation


def _print_profile_help() -> None:
    print("Canonical runtime profiles:")
    for profile in RUNTIME_PROFILES.values():
        print(f"  {profile.name:23s} {profile.purpose}")
    print("\nThe run command defaults to --runtime-profile htp-resident.\n")


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["profiles"]:
        _print_profile_help()
        return
    if arguments and arguments[0] == "run" and any(
        value in ("-h", "--help") for value in arguments[1:]
    ):
        _print_profile_help()
    try:
        normalized = normalize_runtime_argv(arguments)
    except ValueError as error:
        raise SystemExit(f"turboquant_full_model: {error}") from error
    original = sys.argv
    try:
        sys.argv = [str(Path(__file__)), *normalized]
        _implementation.main()
    finally:
        sys.argv = original


if __name__ == "__main__":
    main()
