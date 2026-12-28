"""Transport for a single operator-owned placement. Import is side-effect free.

Only HW calls place_after_grant following the owner decision, from Studio with
the normal live reservation. Tests call exchange_with_mac on a loopback body.
"""
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from scripts import run_q8_mac as loader
from scripts import tinybrain_v8_stream as stream

REVISION = "5a214ffbd625c503253077522770070517bf87b3"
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
    subprocess.run(["git","diff","--exit-code","--quiet",REVISION,"--",
                    "scripts/run_q8_mac.py","scripts/tinybrain_v8_stream.py"],
                   cwd=loader.ROOT,check=True)
    environment = ["T64_SC64_HOLD_PATH="+loader.OPERATOR+"/state/cdb3-hold.json",
                   "T64_SC64_RESERVATION_NAME="+reservation]
    source = source_program()
    return exchange_with_mac(operator_body(out,hold_timeout),
                             lambda: start_publisher(source),environment=environment)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.330 / .339
