"""L258 core-size test #2 (owner 2026-10-19: parallel test on another GPU): L255 recipe with loops 4 -> 6 (compute only,
no new params), on the RTX 3090 outside the queue. Builds argv with the queue's own command(); resumable (rerun = resume)."""
from __future__ import annotations
import json, os, subprocess, sys, datetime
from pathlib import Path
ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"
JOB_ID = "L258_ev3_2p8b_knowledge_int4_1p5x_wsd_loops6"
HERE = ROOT / "direct" / JOB_ID
sys.path.insert(0, str(REPO))
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as queue  # noqa: E402
wave = json.loads((REPO / "experiments/t64_quality/queue_long_v2_append_wave27_l255_wsd.json").read_text(encoding="utf-8"))
recipe = [e for e in wave if e.get("id") == "L255_ev3_2p8b_knowledge_int4_1p5x_wsd"][0]
arch = dict(recipe["arch"]); arch["loops"] = 6
queue.EXTRA_ARCH[JOB_ID] = arch
queue.EXTRA_TRAIN[JOB_ID] = dict(recipe["train"])
queue.EXTRA_QAT_BITS[JOB_ID] = 4
queue.EXTRA_KEEP_CKPTS[JOB_ID] = recipe.get("keep_ckpts", 4)
argv = queue.command({"run": JOB_ID, "kind": "train"})
env = os.environ.copy(); env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"; env["CUDA_VISIBLE_DEVICES"] = "2"
with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
    log.write(f"[launcher {datetime.datetime.now().isoformat()}] argv={json.dumps(argv)}\n[launcher] CUDA_VISIBLE_DEVICES=2 (RTX 3090, PCI order)\n"); log.flush()
    r = subprocess.run(argv, shell=False, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"[launcher] exit={r.returncode}\n")
sys.exit(r.returncode)
