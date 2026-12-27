#!/usr/bin/env python3
"""Stream only the committed N1 capture and decoder sources to the operator host."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HOST = "/Users/tech/T64-build/scan32-v4"
MODULES = ("n1_display_log", "run_n1_display")


def program(revision):
    sources = {}
    for name in MODULES:
        rel = f"scripts/{name}.py"
        sources[name] = (subprocess.check_output(["git", "show", revision + ":" + rel], cwd=ROOT)
                         if revision else (ROOT / rel).read_bytes())
    return f"""import sys, types
sys.path.insert(0, {HOST + '/scripts'!r})
for name, source in {sources!r}.items():
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__file__ = 'scripts/' + name + '.py'
    exec(compile(source, mod.__file__, 'exec'), mod.__dict__)
mod.main(source_revision={revision!r})
""".encode()


def main(argv):
    if not argv or argv[0] not in ("capture", "restore", "replay", "check"):
        raise SystemExit("expected capture, restore, check or replay (see run_n1_display.py)")
    revision = os.environ.get("T64_N1_REVISION")
    if argv[0] in ("capture", "restore") and not revision:
        raise SystemExit("select the operator's pinned T64_N1_REVISION")
    if revision:
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise SystemExit("expected a full commit for T64_N1_REVISION")
        subprocess.run(["git", "diff", "--quiet", revision, "--", "scripts/run_n1_display_mac.py"],
                       cwd=ROOT, check=True)
    env = ["env", "T64_SC64_HOLD_PATH=" + HOST + "/state/cdb3-hold.json"]
    name = os.environ.get("T64_SC64_RESERVATION_NAME")
    if name:
        env.append("T64_SC64_RESERVATION_NAME=" + name)
    command = shlex.join([*env, "python3", "-B", "-", *argv])
    return subprocess.run(["fleet-ssh", "-C", HOST, "mac.local", command],
                          input=program(revision)).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
