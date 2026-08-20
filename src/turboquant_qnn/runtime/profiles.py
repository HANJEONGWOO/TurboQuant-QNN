"""Fail-closed execution profiles for the canonical full-model launcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RuntimeProfile:
    """One complete backend selection for the integrated runtime."""

    name: str
    kv_append_backend: str
    attention_backend: str
    decoder_backend: str
    kv_store: str
    kv_capacity: str
    purpose: str

    def cli_values(self) -> Mapping[str, str]:
        return {
            "--kv-append-backend": self.kv_append_backend,
            "--attention-backend": self.attention_backend,
            "--decoder-backend": self.decoder_backend,
            "--kv-store": self.kv_store,
            "--kv-capacity": self.kv_capacity,
        }


RUNTIME_PROFILES: Mapping[str, RuntimeProfile] = {
    "htp-resident": RuntimeProfile(
        name="htp-resident",
        kv_append_backend="htp",
        attention_backend="htp",
        decoder_backend="htp",
        kv_store="rpcmem",
        kv_capacity="active",
        purpose="canonical HTP-resident decoder",
    ),
    "cpu-decoder-reference": RuntimeProfile(
        name="cpu-decoder-reference",
        kv_append_backend="htp",
        attention_backend="htp",
        decoder_backend="cpu",
        kv_store="rpcmem",
        kv_capacity="active",
        purpose="same HTP linear/append/attention stack with CPU decoder glue",
    ),
}


def _extract_runtime_profile(arguments: list[str]) -> tuple[str, list[str]]:
    profile_name = "htp-resident"
    output: list[str] = []
    seen = False
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value == "--runtime-profile":
            if seen or index + 1 >= len(arguments):
                raise ValueError("--runtime-profile must occur once with a value")
            profile_name = arguments[index + 1]
            seen = True
            index += 2
            continue
        if value.startswith("--runtime-profile="):
            if seen:
                raise ValueError("--runtime-profile must occur once")
            profile_name = value.split("=", 1)[1]
            seen = True
            index += 1
            continue
        output.append(value)
        index += 1
    return profile_name, output


def _option_value(arguments: Sequence[str], option: str) -> tuple[str | None, int]:
    found: str | None = None
    count = 0
    index = 0
    while index < len(arguments):
        value = arguments[index]
        if value == option:
            if index + 1 >= len(arguments):
                raise ValueError(f"{option} requires a value")
            found = arguments[index + 1]
            count += 1
            index += 2
            continue
        if value.startswith(option + "="):
            found = value.split("=", 1)[1]
            count += 1
        index += 1
    return found, count


def normalize_runtime_argv(argv: Sequence[str]) -> list[str]:
    """Apply one complete runtime profile to a legacy full-model argv.

    Non-``run`` commands pass through unchanged and reject the runtime-only
    option. Explicit backend flags may repeat the selected profile but may not
    weaken it. This keeps the canonical launcher fail-closed while the legacy
    launcher remains available for historical experiments.
    """

    arguments = list(argv)
    if not arguments or arguments[0] != "run":
        if any(value == "--runtime-profile" or value.startswith("--runtime-profile=") for value in arguments):
            raise ValueError("--runtime-profile is valid only for the run command")
        return arguments

    profile_name, run_arguments = _extract_runtime_profile(arguments[1:])
    try:
        profile = RUNTIME_PROFILES[profile_name]
    except KeyError as error:
        choices = ", ".join(sorted(RUNTIME_PROFILES))
        raise ValueError(
            f"unknown runtime profile {profile_name!r}; choose one of: {choices}"
        ) from error

    normalized = ["run", *run_arguments]
    for option, required in profile.cli_values().items():
        actual, count = _option_value(normalized[1:], option)
        if count > 1:
            raise ValueError(f"{option} must occur at most once")
        if actual is not None and actual != required:
            raise ValueError(
                f"runtime profile {profile.name} requires {option}={required}, "
                f"got {actual}"
            )
        if actual is None:
            normalized.extend((option, required))
    return normalized
