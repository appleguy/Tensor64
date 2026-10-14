#!/usr/bin/env python3
"""Gate: portable C core (exact CPU backend, host build) vs numpy simulator, per-token logit CRCs."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.e2e_decoder_v1 import blobfmt as B  # noqa: E402
from experiments.t64_quality.e2e_decoder_v1.sim_e2e_v1 import Model, Decoder, generate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--blob", type=Path, required=True); ap.add_argument("--prompts", type=Path, required=True)
ap.add_argument("--new", type=int, default=32); ap.add_argument("--only", type=int)
a = ap.parse_args()
src = ROOT / "benchmarks/n64/e2e_decoder_v1"
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / "host_test"
    subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fno-fast-math", f"-DE_F_CFG={B.F}", f"-DE_LOOPS_CFG={B.LOOPS}", "-o", str(exe), str(src / "host_test.c"), str(src / "e2e_core.c"), "-lm"], check=True)
    dec = Decoder(Model(a.blob)); bad = 0
    for i, p in enumerate(json.loads(a.prompts.read_text())["prompts"]):
        if a.only is not None and i != a.only: continue
        toks, crcs, _ = generate(dec, p["ids"], a.new)
        ids = Path(d) / "ids.txt"; ids.write_text(" ".join(map(str, p["ids"])))
        out = subprocess.run([str(exe), str(a.blob), str(ids), str(a.new)], capture_output=True, text=True, check=True).stdout.split("\n")
        got = [(int(l.split()[0]), int(l.split()[1], 16)) for l in out if l.strip()]
        ok = got == list(zip(toks, crcs)); bad += (not ok)
        print(p["name"], "BIT-EXACT" if ok else "MISMATCH", flush=True)
sys.exit(1 if bad else 0)
