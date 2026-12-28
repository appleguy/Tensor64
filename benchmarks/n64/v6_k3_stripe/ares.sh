#!/usr/bin/env bash
set -euo pipefail
build_dir=/Volumes/NVM/T64-build/v6-k3-stripe-20261228
run() { fleet-ssh -C "$build_dir" mac.local "$@"; }
run 'cat >v6_k3_stripe_ares.bml' <<'BML'
Video
  Driver: Metal
  Blocking: false
  ThreadedRenderer: true
Audio
  Driver: None
Input
  Defocus: Block
Nintendo64
  ExpansionPak: true
  Quality: SD
BML
run 'python3 -B -' <<'PY'
import os
import selectors
import subprocess
import time

cmd = ["/Applications/ares.app/Contents/MacOS/ares", "--system", "Nintendo 64",
       "--no-file-prompt", "--settings-file", "v6_k3_stripe_ares.bml", "v6_k3_stripe.z64"]
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
    try:
        end = time.monotonic()+60
        tail = b""
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while time.monotonic() < end:
                if not selector.select(1):
                    continue
                data = os.read(proc.stdout.fileno(),65536)
                if not data:
                    break
                os.write(1,data)
                tail = (tail+data)[-4096:]
                if b"V6KV,END," in tail and b"\n" in tail.split(b"V6KV,END,")[-1]:
                    break
                if b"V6KV,FAIL," in tail and b"\n" in tail.split(b"V6KV,FAIL,")[-1]:
                    break
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=5)
    if b"V6KV,END,mode=fallback,cases=12,errors=0,restored=1" not in tail:
        raise SystemExit("missing successful V6KV fallback receipt")
PY
