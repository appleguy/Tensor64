"""Score the 1B-token MoE runs L120/L130 (never scored on WRX80; Co-design Lead ask 2026-10-19 for W1 family (c)) on
cuda:1 next to the DPO-off launcher: fixed-val rescore (seed 1996, n 1024, same as the L257 grade) with L255 rescored in
the same call as the reference, then MC600 factual likelihood. Read-only on run dirs. Log: HERE\\launcher.log."""
from __future__ import annotations
import datetime, json, os, subprocess
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
HERE = ROOT / "direct" / "moe_L120_L130_score"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
RUNS = ["L120_rcsk_moe_prevtoken_early", "L130_rcsk_moe_current"]
REF = "L255_ev3_2p8b_knowledge_int4_1p5x_wsd"
rd = lambda r: ROOT / "runs" / f"longq_{r}_20261013"
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "PYTHONPATH": str(REPO)})
HERE.mkdir(parents=True, exist_ok=True)


def run(name, argv):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] start {name} {json.dumps([str(a) for a in argv])}\n")
    with (HERE / f"{name}.log").open("a", encoding="utf-8") as jl:
        r = subprocess.run([str(a) for a in argv], cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT)
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] exit {name} rc={r.returncode}\n")


argv = [PY, "-u", T64 / "val_rescore_v1.py", "--val-seed", "1996", "--val-seqs", "1024", "--device", "cuda",
        "--out", HERE / "fixed_val1996_n1024_L120_L130_L255.json"]
for r in RUNS + [REF]:
    argv += ["--run-dir", rd(r)]
run("rescore", argv)
for r in RUNS:
    run(f"{r}_factual", [PY, "-u", T64 / "eval_factual_likelihood_v1.py", "--checkpoint", rd(r) / "final.pt",
        "--tokenizer", TOK, "--device", "cuda", "--label", r,
        "--out", ROOT / "evals" / f"direct_{r}_factual_likelihood_v1" / "factual_likelihood_v1.json"])
with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
    log.write(f"[launcher {datetime.datetime.now().isoformat()}] finished\n")
