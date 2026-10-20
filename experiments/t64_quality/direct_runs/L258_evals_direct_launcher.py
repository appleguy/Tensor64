"""L258 (L255 recipe, loops 6) base grade on the RTX 3090 right after its training exits (direct\\<job>\\launcher.log
"exit=0"): fixed-val rescore (seed 1996, n 1024) with L255 and L257 rescored in the same call as references, then MC600
factual likelihood (same argv shape as the L257 grade). Read-only on run dirs. Log: HERE\\launcher.log."""
from __future__ import annotations
import datetime, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"; T64 = REPO / "experiments" / "t64_quality"
JOB = "L258_ev3_2p8b_knowledge_int4_1p5x_wsd_loops6"
TRAIN_LOG = ROOT / "direct" / JOB / "launcher.log"
HERE = ROOT / "direct" / "L258_evals"
PY = r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe"
TOK = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
REFS = ["L255_ev3_2p8b_knowledge_int4_1p5x_wsd", "L257_ev3_2p8b_knowledge_int4_1p5x_wsd_ffn2048"]
rd = lambda r: ROOT / "runs" / f"longq_{r}_20261013"
ENV = os.environ.copy()
ENV.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "2", "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4", "PYTHONPATH": str(REPO)})
HERE.mkdir(parents=True, exist_ok=True)


def say(msg):
    with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n")


def run(name, argv):
    say(f"start {name} {json.dumps([str(a) for a in argv])}")
    with (HERE / f"{name}.log").open("a", encoding="utf-8") as jl:
        r = subprocess.run([str(a) for a in argv], cwd=REPO, env=ENV, stdout=jl, stderr=subprocess.STDOUT)
    say(f"exit {name} rc={r.returncode}")
    return r.returncode == 0


while True:
    text = TRAIN_LOG.read_text(encoding="utf-8", errors="replace")
    if "[launcher] exit=" in text:
        break
    time.sleep(60)
if "[launcher] exit=0" not in text or not (rd(JOB) / "final.pt").is_file():
    say("L258 training did not exit 0 or final.pt missing; no evals"); sys.exit(1)
if not (rd(JOB) / "receipt.json").is_file():
    # Direct runs get no queue receipt; write it with the queue's own receipt() (val_rescore_v1 needs it).
    sys.path.insert(0, str(REPO))
    from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as queue  # noqa: E402
    wave = json.loads((T64 / "queue_long_v2_append_wave27_l255_wsd.json").read_text(encoding="utf-8"))
    recipe = [e for e in wave if e.get("id") == "L255_ev3_2p8b_knowledge_int4_1p5x_wsd"][0]
    arch = dict(recipe["arch"]); arch["loops"] = 6
    queue.EXTRA_ARCH[JOB] = arch; queue.EXTRA_TRAIN[JOB] = dict(recipe["train"]); queue.EXTRA_QAT_BITS[JOB] = 4
    say(f"receipt written: {json.dumps(queue.receipt({'run': JOB, 'kind': 'train'}))[:300]}")
argv = [PY, "-u", T64 / "val_rescore_v1.py", "--val-seed", "1996", "--val-seqs", "1024", "--device", "cuda",
        "--out", HERE / "fixed_val1996_n1024_L258_L255_L257.json"]
for r in [JOB, *REFS]:
    argv += ["--run-dir", rd(r)]
ok = run("rescore", argv)
fout = ROOT / "evals" / f"direct_{JOB}_factual_likelihood_v1" / "factual_likelihood_v1.json"
ok &= fout.is_file() or run("factual", [PY, "-u", T64 / "eval_factual_likelihood_v1.py", "--checkpoint", rd(JOB) / "final.pt",
          "--tokenizer", TOK, "--device", "cuda", "--label", JOB,
          "--out", ROOT / "evals" / f"direct_{JOB}_factual_likelihood_v1" / "factual_likelihood_v1.json"])
say(f"finished ok={ok}")
