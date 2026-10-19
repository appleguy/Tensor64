"""wave31b L97o eval rows, run DIRECTLY on cuda:1 (2026-10-19). The running --tick chain hit MAX_CHAINED_JOBS=24 at
15:17 PDT, so lane 1 sat idle with these rows queued until L256 ends (~20:15). Builds each argv with the queue's own
command() (same outputs/paths as a queue run), runs them in order, then adds the succeeded ids to skip.json so the next
tick does not rerun them. Log: T:\\z-scratch\\t64q1\\direct\\L97o_evals\\launcher.log."""
from __future__ import annotations
import datetime, json, os, subprocess, sys
from pathlib import Path
ROOT = Path(r"T:\z-scratch\t64q1"); REPO = ROOT / "repo"
HERE = ROOT / "direct" / "L97o_evals"
sys.path.insert(0, str(REPO))
from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as queue  # noqa: E402

PREFIX = "L97o_ifc12_c96_e1_on_L257_"
GPU = "1"
state = queue.inspect_state(queue.Q / "state.json")
queue.merge_appended(state); queue.register_appended(state)
jobs = [j for j in state["jobs"] if j["id"].startswith(PREFIX) and j["state"] == "queued"]
HERE.mkdir(parents=True, exist_ok=True)
done = []
with (HERE / "launcher.log").open("a", encoding="utf-8") as log:
    def say(msg):
        log.write(f"[launcher {datetime.datetime.now().isoformat()}] {msg}\n"); log.flush()
    say(f"jobs={json.dumps([j['id'] for j in jobs])} CUDA_VISIBLE_DEVICES={GPU}")
    for job in jobs:
        argv = queue.command(job)
        env = os.environ.copy()
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": GPU, "OMP_NUM_THREADS": "4",
                    "MKL_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": str(REPO)})
        say(f"start {job['id']} argv={json.dumps(argv)}")
        with (HERE / f"{job['id']}.log").open("a", encoding="utf-8") as jl:
            r = subprocess.run(argv, shell=False, cwd=REPO, env=env, stdout=jl, stderr=subprocess.STDOUT)
        say(f"exit {job['id']} rc={r.returncode}")
        if r.returncode == 0:
            done.append(job["id"])
    if done:
        say("skip.json += " + json.dumps(queue.set_skip(json.dumps(sorted(set(queue.read_skip()) | set(done))))))
    say(f"finished {len(done)}/{len(jobs)}")
sys.exit(0 if len(done) == len(jobs) else 1)
