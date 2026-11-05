"""Host-test C builds. No build output belongs in the source checkout."""

import atexit
import os
from pathlib import Path
import platform
import subprocess
import tempfile

_SCRATCH = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
_SCRATCH.mkdir(parents=True, exist_ok=True)
_FLAGS = ["-mcpu=native"] if platform.machine() == "arm64" else ["-march=native"]
_FLAGS += ["-fno-fast-math", "-ffp-contract=off"]


def TemporaryDirectory(*args, **kwargs):
    kwargs.setdefault("dir", _SCRATCH)
    kwargs.setdefault("prefix", "t64-abi-v2-")
    return tempfile.TemporaryDirectory(*args, **kwargs)


_session = TemporaryDirectory()
atexit.register(_session.cleanup)


def build_dir():
    # Older class fixtures retain their CDLL until process exit.
    return Path(_session.name)


def run(argv, **kwargs):
    """Preserve checked subprocess behavior and apply the host numerical flags."""
    if argv[0] != "cc":
        raise ValueError("only host C compilation is supported")
    env = os.environ.copy()
    env.update(kwargs.pop("env", {}))
    env["TMPDIR"] = str(build_dir())
    kwargs["env"] = env
    return subprocess.run([argv[0], *_FLAGS, *argv[1:]], **kwargs)
