"""L256 (10B-token WSD on G1) "G1 as built" grade, run spec 2026-10-19_10b_wsd_run_spec_v1.md gate: fixed-val rescore
(seed 1996, n 1024) of L256 final with L255 rescored in the same call as the reference. The queue already wrote L256's
receipt and MC600 (evals\\longq_L256_*_factual_likelihood_v1_20261013). Runs next to the queue on the GPU given as argv[1]
(default 1; small eval). Read-only on run dirs. Log: HERE\\launcher.log."""
from __future__ import annotations
import datetime, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
JOB = "L256_g1_10b_knowledge_int4_1p5x_wsd"
REFS = ["L255_ev3_2p8b_knowledge_int4_1p5x_wsd"]
HERE = ROOT / "direct" / "L256_evals"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
rd = lambda r: ROOT / "runs" / f"longq_{r}_20261013"
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": sys.argv[1] if len(sys.argv) > 1 else "1",
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONPATH": str(REPO)})
HERE.mkdir(parents=True, exist_ok=True)


def say(msg):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n")


argv = [PY, "-u", T64 / "val_rescore_v1.py", "--val-seed", "1996", "--val-seqs", "1024", "--device", "cuda",
        "--out", HERE / "fixed_val1996_n1024_L256_L255.json"]
for r in [JOB, *REFS]:
    argv += ["--run-dir", rd(r)]
say(f"start rescore {json.dumps([str(a) for a in argv])}")
with (HERE / "rescore.log").open("a", encoding="utf-8") as jl:
    rc = subprocess.run([str(a) for a in argv], cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT).returncode
say(f"finished ok={rc == 0}")
