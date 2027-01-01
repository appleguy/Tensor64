"""Transport for a single operator-owned placement. Import is side-effect free.

Only HW calls place_after_grant from Studio with the normal live reservation.
Use python3 -B -m scripts.tinybrain_v8_operator for the separate answer
capture and idle restore. All three operations use one reviewed Git tree.
"""
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import ModuleType

if __package__:
    from .run_q8_mac import MAC_SC64_LOCK, remote_command
else:
    from run_q8_mac import MAC_SC64_LOCK, remote_command

REVISION = "5a214ffbd625c503253077522770070517bf87b3"
ROOT = Path(__file__).resolve().parents[1]


def _pinned(name):
    # The launcher owns the registry too. Reading only its dependencies from
    # Git would still mix a newer working-tree SOURCES with the old revision.
    rel = f"scripts/{name}.py"
    code = subprocess.check_output(["git", "show", f"{REVISION}:{rel}"], cwd=ROOT)
    module = ModuleType(f"_v8_{name}")
    module.__file__ = str(ROOT / rel)
    exec(compile(code, module.__file__, "exec"), vars(module))
    return module


loader = _pinned("run_q8_mac")
stream = _pinned("tinybrain_v8_stream")
EXPORTER = "ffbf92a16a2e1d03ef4c3f76503032519dcb937b"
FLUX = ["fleet-ssh", "-C", "/mnt/d/t64", "flux"]
PYTHON = "/mnt/d/t64/lmeval-20261226/venv/bin/python"
MAC = ["fleet-ssh", "-C", loader.OPERATOR, "mac.local"]
ORIGINALS = "/mnt/d/t64/hf/hub/models--nkthebass--tinybrainbot-360m-a75m-v6-think/snapshots/97075ade5107b384c1587ae6365dc40ecb754d72"
EXTRA = {"tinybrain_v8_stream": "scripts/tinybrain_v8_stream.py",
         "tinybrain_v8_hw": "scripts/tinybrain_v8_hw.py"}


def source_program():
    """The .300 native exporter runs on Flux with its in-place publisher inputs."""
    source = b"import sys, types\n"
    for name in ("active_experts", "weight_pair", "weight_mix", "v8_value_stripe32", "export_v8"):
        rel = "benchmarks/n64/tinybrain/" + name + ".py"
        data = subprocess.check_output(["git","show", EXPORTER+":"+rel], cwd=loader.ROOT)
        source += (f"m=sys.modules[{name!r}]=types.ModuleType({name!r})\n"
                   f"m.__file__={rel!r}\n"
                   f"exec(compile({data!r},m.__file__,'exec'),vars(m))\n").encode()
    args = [ORIGINALS + "/tinybrainbot-360m-a75m-v6-think-" + q + ".gguf"
            for q in ("Q4_K_M","Q8_0")]
    return source + f"raise SystemExit(m.main({args+['--stream-native']!r}))\n".encode()


def start_publisher(program):
    child = subprocess.Popen([*FLUX, PYTHON, "-B", "-"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, bufsize=0)
    try:
        with child.stdin:
            with stream._timed(child.stdin, stream.monotonic()+60) as out:
                stream._write(out, program)
        return child
    except BaseException:
        child.kill()
        child.wait()
        raise


def modules(extra=None):
    return loader.module_program(REVISION, extra_sources={**EXTRA, **(extra or {})})


def bootstrap(length):
    # Read only the source frame. There are no incoming model bytes until the
    # remote callback has emitted its readiness line.
    return ("import sys\n"
            f"src = sys.stdin.buffer.read({length})\n"
            f"if len(src) != {length}: raise SystemExit('short operator program')\n"
            "exec(compile(src, '<operator>', 'exec'))\n")


def exchange_with_mac(body, publisher, *, image=stream.NATIVE, environment=()):
    command = shlex.join(["env", *environment, "python3", "-u", "-B", "-c", bootstrap(len(body))])
    with subprocess.Popen([*MAC,command], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0) as receiver:
        return stream.exchange(receiver,body,publisher,image=image)


def operator_body(out, hold_timeout):
    if not Path(out).is_absolute() or not math.isfinite(hold_timeout) or hold_timeout<=0:
        raise ValueError("expected absolute Mac evidence directory and positive session limit")
    return modules() + (f"""
import json
receipt = sys.modules['tinybrain_v8_hw'].run_operator(
    sys.modules['tinybrain_v8_stream'].operator_bridge,
    out=pathlib.Path({str(out)!r}), source_revision={REVISION!r},
    hold_timeout={float(hold_timeout)!r})
print(json.dumps(receipt,allow_nan=False),flush=True)
""").encode()


def place_after_grant(out, hold_timeout=3600):
    """HW only, after a separate grant and reservation.

    The session includes the initial inventory (480 s), upload and readback
    (1800 s combined), and the final inventory and idle sequence (720 s).
    """
    reservation = os.environ.get("T64_SC64_RESERVATION_NAME")
    if not reservation or os.environ.get("T64_SC64_SESSION_ACTIVE"):
        raise RuntimeError("use the HW reservation outside any existing device session")
    environment = ["T64_SC64_HOLD_PATH="+loader.OPERATOR+"/state/cdb3-hold.json",
                   "T64_SC64_LOCK_PATH="+MAC_SC64_LOCK,
                   "T64_SC64_RESERVATION_NAME="+reservation]
    source = source_program()
    return exchange_with_mac(operator_body(out,hold_timeout),
                             lambda: start_publisher(source),environment=environment)


def answer(args):
    """Same Mac CLI and reservation as run_q8_mac, using its pinned registry."""
    if not args or args[0] not in ("capture", "restore", "replay"):
        raise SystemExit("expected capture, restore or replay")
    if args[0] != "restore" and args[1:2] not in (["tinybrain-answer"], ["tinybrain-answer-fast"]):
        raise SystemExit("expected tinybrain-answer or tinybrain-answer-fast")
    if args[0] == "replay" and "-" in args:
        raise SystemExit("provide a log path on the Mac Pro")
    if args[0] != "replay" and (not os.environ.get("T64_SC64_RESERVATION_NAME")
                               or os.environ.get("T64_SC64_SESSION_ACTIVE")):
        raise RuntimeError("use the HW reservation outside any existing device session")
    pin = os.environ.get("T64_Q8_REVISION")
    if pin and pin != REVISION:
        raise ValueError(f"V8 runner requires {REVISION}")
    return subprocess.run([*MAC, remote_command(args)],
                          input=loader.program(REVISION)).returncode


if __name__ == "__main__":
    raise SystemExit(answer(sys.argv[1:]))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
