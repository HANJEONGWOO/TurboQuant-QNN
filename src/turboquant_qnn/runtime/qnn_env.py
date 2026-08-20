"""QAIRT environment discovery and validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# The x86 host toolchain lives under this arch directory in a QAIRT install.
_HOST_ARCH = "x86_64-linux-clang"
_DEFAULT_QNN_VENV_PYTHON = Path.home() / "qnn-venv" / "bin" / "python"


def version_key(name: str) -> tuple[int, ...]:
    """Numeric sort key for a QAIRT version directory name.

    ``"2.48.0.260626"`` -> ``(2, 48, 0, 260626)``.  Plain string sorting would
    order ``2.9.x`` after ``2.48.x``, picking the older SDK.
    """

    return tuple(int(part) for part in re.findall(r"\d+", name)) or (0,)


@dataclass(frozen=True)
class QnnEnv:
    """Locations and process environment for a QAIRT (QNN) x86 toolchain.

    ``sdk_root`` is a concrete versioned install, for example
    ``~/qairt/2.48.0.260626``.  ``builder_python`` is an interpreter that can
    import ``onnx`` and the QAIRT converter (the separate ``qnn-venv`` here),
    used only when building a DLC; execution goes through the compiled
    ``qnn-net-run`` binary and needs no Python.
    """

    sdk_root: Path
    builder_python: Path = _DEFAULT_QNN_VENV_PYTHON

    def __post_init__(self) -> None:
        if not self.host_bin.is_dir():
            raise FileNotFoundError(f"QAIRT host bin not found: {self.host_bin}")
        if not self.host_lib.is_dir():
            raise FileNotFoundError(f"QAIRT host lib not found: {self.host_lib}")

    @property
    def host_bin(self) -> Path:
        return self.sdk_root / "bin" / _HOST_ARCH

    @property
    def host_lib(self) -> Path:
        return self.sdk_root / "lib" / _HOST_ARCH

    @property
    def python_lib(self) -> Path:
        return self.sdk_root / "lib" / "python"

    def tool(self, name: str) -> Path:
        path = self.host_bin / name
        if not path.exists():
            raise FileNotFoundError(f"QAIRT tool not found: {path}")
        return path

    def backend(self, name: str = "libQnnCpu.so") -> Path:
        path = self.host_lib / name
        if not path.exists():
            raise FileNotFoundError(f"QAIRT backend not found: {path}")
        return path

    def process_env(self, *, extra_pythonpath: bool = False) -> dict[str, str]:
        """Environment for invoking QAIRT tools as subprocesses."""

        env = dict(os.environ)
        env["QNN_SDK_ROOT"] = str(self.sdk_root)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(self.host_lib), env.get("LD_LIBRARY_PATH", "")]
        ).rstrip(os.pathsep)
        if extra_pythonpath:
            env["PYTHONPATH"] = os.pathsep.join(
                [str(self.python_lib), env.get("PYTHONPATH", "")]
            ).rstrip(os.pathsep)
        return env

    @classmethod
    def discover(
        cls,
        sdk_root: str | os.PathLike[str] | None = None,
        builder_python: str | os.PathLike[str] | None = None,
    ) -> "QnnEnv":
        """Resolve a QAIRT install from an explicit path, ``$QNN_SDK_ROOT``, or
        the newest ``~/qairt/<version>`` directory."""

        python = Path(builder_python) if builder_python else _DEFAULT_QNN_VENV_PYTHON
        if sdk_root:
            return cls(Path(sdk_root).expanduser(), python)
        env_root = os.environ.get("QNN_SDK_ROOT")
        if env_root:
            return cls(Path(env_root).expanduser(), python)
        base = Path.home() / "qairt"
        candidates = [p for p in base.glob("*") if (p / "bin" / _HOST_ARCH).is_dir()]
        if not candidates:
            raise FileNotFoundError(
                f"no QAIRT install found under {base}; set QNN_SDK_ROOT or pass sdk_root"
            )
        # Numeric ordering: lexicographic sorting would rank 2.9.x above 2.48.x.
        return cls(max(candidates, key=lambda p: version_key(p.name)), python)
