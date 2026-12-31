"""HW launcher for the host-only single-band SD placement."""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from time import monotonic

from scripts import run_q8_mac as loader
from scripts import tinybrain_v8_operator as prior
from scripts import tinybrain_v8_stream as stream
from scripts.tinybrain_band_stream import BAND, TARGET


def place(out):
    who = os.environ.get("T64_SC64_RESERVATION_NAME")
    if not who or os.environ.get("T64_SC64_SESSION_ACTIVE") or not Path(out).is_absolute():
        raise ValueError("expected an outer named reservation and absolute Mac output")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=loader.ROOT, text=True).strip()
    extras = {"tinybrain_v8_stream": "scripts/tinybrain_v8_stream.py",
              "tinybrain_v8_hw": "scripts/tinybrain_v8_hw.py",
              "tinybrain_band_stream": "scripts/tinybrain_band_stream.py",
              "tinybrain_band_hw": "scripts/tinybrain_band_hw.py"}
    body = loader.module_program(revision, extra_sources=extras) + (
        f"\nimport json\nprint(json.dumps(sys.modules['tinybrain_band_hw'].run({str(out)!r}),"
        "allow_nan=False),flush=True)\n").encode()
    environment = ["T64_SC64_HOLD_PATH=" + loader.OPERATOR + "/state/cdb3-hold.json",
                   "T64_SC64_RESERVATION_NAME=" + who]
    if os.environ.get("T64_BAND_UP") == "1":
        environment.append("T64_BAND_UP=1")
    if os.environ.get("T64_FULL_PACKED") == "1":
        environment.append("T64_FULL_PACKED=1")
    order = os.environ.get("T64_Q4_ORDER") == "1"
    if order:
        environment.append("T64_Q4_ORDER=1")
    command = shlex.join(["env", *environment, "python3", "-u", "-B", "-c", prior.bootstrap(len(body))])
    with subprocess.Popen([*prior.MAC, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          bufsize=0) as receiver:
        with stream._timed(receiver.stdin, monotonic()+480) as tx:
            stream._write(tx, body)
        with stream._timed(receiver.stdout, monotonic()+480) as rx:
            marker = (stream.READY + "\n").encode()
            if stream._block(rx, len(marker)) != marker:
                raise stream.StreamError("operator did not report readiness")
        source_command = ["fleet-ssh", "flux", "cat", "/mnt/d/t64/packed-v8-20261228/v8.bin"] if os.environ.get("T64_FULL_PACKED") == "1" else ["fleet-ssh", "flux", "dd",
                    "if=/mnt/d/t64/packed-v8-20261228/v8.bin", "bs=512", "skip=" + ("104226" if os.environ.get("T64_BAND_UP") == "1" else "93324"),
                    "count=56", "status=none"]
        if order:
            source_command = ["fleet-ssh", "mac.local", "cat", "/Volumes/NVM/T64-build/t64-q4-read-order-20261230.bin"]
        producer = subprocess.Popen(source_command, stdout=subprocess.PIPE, bufsize=0)
        sent = stream.send_export(producer, receiver.stdin, BAND, deadline=monotonic()+1800)
        receiver.stdin = None
        output, _ = stream._complete(receiver, 1800 if order or os.environ.get("T64_FULL_PACKED") == "1" else 720)
        if receiver.returncode:
            raise stream.StreamError("host placement failed; inspect the Mac receipt")
        report = json.loads(output)
        if (report.get("status") != "complete" or report.get("target") != TARGET
                or report.get("board") != "idle-image-verified"
                or report.get("media") != "content-and-extent-verified"
                or report.get("bridge", {}).get("uploaded") != sent
                or report.get("bridge", {}).get("readback") != sent):
            raise stream.StreamError("placement receipt did not confirm the requested band")
        return report


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected a new absolute Mac evidence directory")
    print(json.dumps(place(sys.argv[1]), allow_nan=False))


# Author: tensor64-hw, Codex GPT-6, session 01a2b8a5-0c9c-7ba2-bf14-55eac02f9eb0.
