#!/usr/bin/env python3
"""Durable, native-Windows, single-CUDA-job Tensor64 English/facts queue.

One tick runs at most one eligible job. Windows byte lock and atomic JSON
state prevent overlap. Only short canaries, immutable 48x128 evaluations
and paired comparison are executable; longer/MoE tasks are deliberately
recorded but HARD blocked for independent human promotion.
No inferred inference idle from utilization alone. No service termination.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(r"T:\z-scratch\t64q1")
_QUEUE_RELEASE_BINDING = None
_QUEUE_PIN_KEYS = (
    "T64_QUEUE_SOURCE_ROOT", "T64_QUEUE_SOURCE_COMMIT",
    "T64_QUEUE_SOURCE_RECEIPT_SHA256", "T64_QUEUE_SOURCE_FILES_SHA256",
)
if any(name in os.environ for name in _QUEUE_PIN_KEYS):
    _candidate = os.environ.get("T64_QUEUE_SOURCE_ROOT")
    if not _candidate:
        raise RuntimeError("Source-root pin is required when any queue pin is present")
    # Resolve pinned source only through an explicit opt-in. The standard T: path
    # remains unchanged when all four environment values are absent.
    # Pin the source's entrypoints and package bootstrap BEFORE importing any
    # release code. Otherwise a bad helper/__init__.py can execute before
    # bind_queue_source checks the receipt and manifest.
    import hashlib as _src_hashlib
    import re as _src_re
    _pinned = {key: os.environ.get(key) for key in _QUEUE_PIN_KEYS}
    if any(not value for value in _pinned.values()):
        raise RuntimeError("Incomplete Tensor64 source-release environment pins")
    _candidate_root = Path(_candidate)
    if (not _candidate_root.is_absolute() or not _candidate_root.is_dir()
            or _candidate_root.is_symlink()
            or getattr(_candidate_root, "is_junction", lambda: False)()
            or (os.name == "nt" and (
                _candidate_root.drive.upper() == "N:"
                or str(_candidate_root).startswith("\\\\")))):
        raise RuntimeError("Pinned source must be an ordinary local directory")
    if (not _src_re.fullmatch(r"[0-9a-f]{40}", _pinned["T64_QUEUE_SOURCE_COMMIT"])
            or any(not _src_re.fullmatch(r"[0-9a-f]{64}", _pinned[key])
                   for key in ("T64_QUEUE_SOURCE_RECEIPT_SHA256",
                               "T64_QUEUE_SOURCE_FILES_SHA256"))):
        raise RuntimeError("Invalid Tensor64 pinned source identity")
    _self_path = _candidate_root / "experiments/t64_quality" / Path(__file__).name
    if (os.path.normcase(str(_self_path)) !=
            os.path.normcase(str(Path(__file__).absolute()))):
        raise RuntimeError("Pinned source entrypoint path mismatch")
    def _bootstrap_hash(file_path):
        if (file_path.is_symlink() or not file_path.is_file()
                or getattr(file_path, "is_junction", lambda: False)()):
            raise RuntimeError("Pinned source contains a missing or linked bootstrap file")
        return _src_hashlib.sha256(file_path.read_bytes()).hexdigest()
    _receipt_file = _candidate_root / "SOURCE_RECEIPT.json"
    _manifest_file = _candidate_root / "QUEUE_SOURCE_FILES_SHA256.json"
    if (_bootstrap_hash(_receipt_file) != _pinned["T64_QUEUE_SOURCE_RECEIPT_SHA256"]
            or _bootstrap_hash(_manifest_file) != _pinned["T64_QUEUE_SOURCE_FILES_SHA256"]):
        raise RuntimeError("Pinned source receipt/manifest mismatch before import")
    _receipt_obj = json.loads(_receipt_file.read_text(encoding="utf-8"))
    _manifest_obj = json.loads(_manifest_file.read_text(encoding="utf-8"))
    _files = _manifest_obj.get("files", {})
    if (not isinstance(_files, dict)
            or _receipt_obj.get("commit") != _pinned["T64_QUEUE_SOURCE_COMMIT"]
            or _manifest_obj.get("commit") != _pinned["T64_QUEUE_SOURCE_COMMIT"]
            or _manifest_obj.get("receipt_sha256") !=
               _pinned["T64_QUEUE_SOURCE_RECEIPT_SHA256"]):
        raise RuntimeError("Pinned source identity mismatch before import")
    _critical = [
        "experiments/t64_quality/queue_source_release_v1.py",
        "experiments/t64_quality/queue_english_facts_wrx80_v1.py",
        "experiments/t64_quality/queue_english_facts_long_wrx80_v2.py",
    ]
    # A newly injected package initializer is executable import code too.
    for _rel in ("experiments/__init__.py",
                 "experiments/t64_quality/__init__.py"):
        if (_candidate_root / _rel).exists():
            _critical.append(_rel)
    for _rel in _critical:
        _wanted = _files.get(_rel)
        if (not isinstance(_wanted, str)
                or not _src_re.fullmatch(r"[0-9a-f]{64}", _wanted)
                or _bootstrap_hash(_candidate_root / _rel) != _wanted):
            raise RuntimeError("Pinned source bootstrap file mismatch: " + _rel)
    sys.path.insert(0, _candidate)
    from experiments.t64_quality.queue_source_release_v1 import (
        bind_queue_source, verify_bound_source,
    )
    REPO, _QUEUE_RELEASE_BINDING = bind_queue_source(__file__, ROOT / "repo")
else:
    REPO = ROOT / "repo"
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
Q = ROOT / "queue" / "english_facts_20261014"
PYTHON = Path(r"E:\Tensor64\corpus-cache\tools\english_facts_venv\Scripts\python.exe")
TOKENIZER = Path(r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json")
CORPUS = Path(r"E:\Tensor64\corpus-cache\compiled")
RUNS = ROOT / "runs"
EVALS = ROOT / "evals"
GIB = 1024**3
GPU_FREE_MIN = 16384
PIPELINE = [
    ("10_dense_conservative_48", (), "dense_conservative"),
    ("20_dense_refined_48", ("10_dense_conservative_48",), "dense_refined"),
    ("30_eval_dense_conservative_48x128", ("20_dense_refined_48",), "eval_conservative"),
    ("40_eval_dense_refined_48x128", ("30_eval_dense_conservative_48x128",), "eval_refined"),
    ("50_pair_factual_review_required", ("40_eval_dense_refined_48x128",), "paired"),
    ("60_historical_G11_sft_v5_canary48", ("50_pair_factual_review_required",), "sft"),
    ("70_eval_sft_v5_48x128", ("60_historical_G11_sft_v5_canary48",), "eval_sft"),
]
GATED = [
    ("80_dense_2k_matched_studies", "human_48x128_dense_quality_promotion"),
    ("90_sft_v5_2k_study", "human_48x128_sft_quality_promotion"),
    ("100_moe32_e128_q25", "human_48x128_dense_quality_promotion"),
    ("110_moe32_e128_q50", "human_48x128_dense_quality_promotion"),
    ("120_moe32_e256_q25", "human_48x128_dense_quality_promotion"),
    ("130_moe32_e256_q50", "human_48x128_dense_quality_promotion"),
    ("140_dense_20k_80k_studies", "independent_2k_20k_quality_promotion"),
]
RUN_NAMES = {
    "dense_conservative": "canary48_conservative_seed1996",
    "dense_refined": "canary48_refined_seed1996",
    "sft": "persona_free_english_sft_v5_cuda_20261013_v12",
}
MODEL_FILES = {
    "eval_conservative": RUNS / RUN_NAMES["dense_conservative"] / "final.pt",
    "eval_refined": RUNS / RUN_NAMES["dense_refined"] / "final.pt",
    "eval_sft": RUNS / RUN_NAMES["sft"] / "canary48" / "final.pt",
}
EVAL_DIRS = {
    "eval_conservative": EVALS / "english_facts_dense_conservative_canary48_48x128_20261014",
    "eval_refined": EVALS / "english_facts_dense_refined_canary48_48x128_20261014",
    "eval_sft": EVALS / "english_facts_historical_sft_v5_canary48_48x128_20261014",
}
PAIR_REPORT = EVALS / "english_facts_dense_canary48_paired_48x128_20261014.json"
HEAVY_PROCESSES = (
    "native_windows_entry.py", "deepseek_v41", "deepseek-v41", "colibri.exe",
    "llama-server.exe", "llama_server.exe", "train_t64cs.py",
    "train_existing_assistant_sft_v2.py", "train_moe32_english_facts_qat_cuda_v1.py",
    "train_english_facts_matched_v1.py", "torchrun", "llama.cpp",
)
SCHEMA = "t64-English-facts-WRX80-durable-single-gpu-queue-v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path: Path, value: dict):
    tmp = path.with_name(path.name + ".new")
    if tmp.exists():
        raise RuntimeError("Stale atomic queue state; investigate before continuing")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    # Windows: os.replace raises PermissionError while ANY other process (an agent polling state.json, a backup scan) has the
    # target open. Retry instead of abandoning a fully written .new (that left the queue wedged on 2026-10-16 09:34).
    last = None
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last = exc
            time.sleep(0.5)
    raise last


def initial_state():
    return {
        "schema": SCHEMA,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "owner_rule": "Single CUDA job; no inference displacement; no automatic long studies",
        "jobs": [
            {"id": jid, "dependencies": list(deps), "kind": kind,
             "state": "queued", "attempts": 0}
            for jid, deps, kind in PIPELINE
        ] + [
            {"id": jid, "dependencies": ["50_pair_factual_review_required"],
             "kind": "human_gated", "state": "human_review_required",
             "approval": gate, "attempts": 0}
            for jid, gate in GATED
        ],
    }


def inspect_state(path: Path):
    state = json.loads(path.read_text(encoding="utf-8"))
    expected = initial_state()
    if state.get("schema") != SCHEMA:
        raise RuntimeError("Queue format changed")
    ids = [x["id"] for x in state["jobs"]]
    if ids != [x["id"] for x in expected["jobs"]]:
        raise RuntimeError("Queue job identities/order changed")
    for row, base in zip(state["jobs"], expected["jobs"]):
        if row["kind"] != base["kind"] or row["dependencies"] != base["dependencies"]:
            raise RuntimeError("Queue job dependencies or types changed")
        if row["kind"] == "human_gated" and row["state"] != "human_review_required":
            raise RuntimeError("Human-gated studies cannot be auto-admitted")
    return state


@contextlib.contextmanager
def exclusive_lock():
    if os.name != "nt":
        raise RuntimeError("WRX80 native Windows-only queue")
    import msvcrt
    lock = Q / "worker.lock"
    with lock.open("a+b") as f:
        f.seek(0, 2)
        if f.tell() == 0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another queue worker already owns the singleton lock") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def available_resources():
    """Advice only: per-stage launchers independently repeat admission."""
    if os.name != "nt" or sys.platform != "win32":
        raise RuntimeError("Native Windows job consumer only")
    if _QUEUE_RELEASE_BINDING is not None:
        # Validate all pinned source files before any CUDA admission/dispatch.
        verify_bound_source(_QUEUE_RELEASE_BINDING, full=True)
    elif subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"],
                                text=True, timeout=20).strip() != "main":
        raise RuntimeError("Cannot consume training from non-main checkout")
    if not PYTHON.is_file() or not TOKENIZER.is_file():
        raise RuntimeError("Pinned isolated Python or tokenizer missing")
    free = shutil.disk_usage(ROOT).free
    e_free = shutil.disk_usage(CORPUS).free
    data = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=20).strip().splitlines()
    if len(data) != 1:
        raise RuntimeError("Expected exactly one WRX80 CUDA device")
    gpu_free, gpu_used, util = [int(s.strip()) for s in data[0].split(",")]
    p = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
        "Get-CimInstance Win32_Process | Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"],
        text=True, capture_output=True, check=True, timeout=35)
    proc = json.loads(p.stdout) if p.stdout.strip() else []
    if isinstance(proc, dict):
        proc = [proc]
    active = []
    own_pids = {os.getpid(), os.getppid()}
    for item in proc:
        if int(item["ProcessId"]) in own_pids:
            continue
        name = str(item.get("Name") or "").lower()
        cmd = str(item.get("CommandLine") or "").lower()
        if name in ("powershell.exe", "cmd.exe", "pwsh.exe"):
            continue
        if any(term in (cmd + " " + name) for term in HEAVY_PROCESSES):
            active.append({"pid": int(item["ProcessId"]), "name": name})
    reasons = []
    if gpu_free < GPU_FREE_MIN:
        reasons.append(f"GPU available {gpu_free} MiB < required {GPU_FREE_MIN}")
    if util >= 60:
        reasons.append(f"GPU utilization {util}% >= protected 60%")
    if e_free < 40 * GIB:
        reasons.append("E: protected 40 GiB corpus floor")
    if free < 13 * GIB:
        reasons.append("T: 8 GiB checkpoint budget + 5 GiB reserve unavailable")
    if active:
        reasons.append(f"Competing GPU/inference process: {active}")
    return {
        "gpu_free_mib": gpu_free, "gpu_used_mib": gpu_used,
        "gpu_util_pct": util, "e_free_gib": round(e_free/GIB, 2),
        "t_free_gib": round(free/GIB, 2),
        "active_heavy_processes": active,
    }, reasons


def commands(kind: str):
    base = [str(PYTHON), "-u"]
    if kind in ("dense_conservative", "dense_refined"):
        arm = "conservative" if kind.endswith("conservative") else "refined"
        return [*base, str(REPO/"experiments/t64_quality/train_english_facts_matched_v1.py"),
                "--arm", arm, "--stage", "canary48",
                "--cache-root", str(CORPUS), "--audit-root", str(EVALS),
                "--tokenizer-json", str(TOKENIZER), "--output-root", str(RUNS)]
    if kind == "sft":
        return [*base, str(REPO/"experiments/t64_quality/run_clean_english_sft_cuda_v12.py")]
    if kind.startswith("eval_"):
        cp = MODEL_FILES[kind]
        if not cp.is_file() or cp.is_symlink():
            raise RuntimeError("Missing strictly immutable completed checkpoint: "+str(cp))
        return [*base, str(REPO/"experiments/t64_quality/eval_english_facts_checkpoint_v2.py"),
                "--checkpoint", str(cp), "--checkpoint-sha256", sha(cp),
                "--tokenizer", str(TOKENIZER), "--outdir", str(EVAL_DIRS[kind]),
                "--device", "cuda", "--limit", "48", "--max-new-tokens", "128"]
    if kind == "paired":
        return [*base, str(REPO/"experiments/t64_quality/compare_english_facts_generations_v1.py"),
                "--left", str(EVAL_DIRS["eval_conservative"]),
                "--right", str(EVAL_DIRS["eval_refined"]),
                "--output", str(PAIR_REPORT)]
    raise ValueError("Attempt to execute human-gated or unknown queue kind")


def complete_receipt(kind):
    if kind in ("dense_conservative", "dense_refined"):
        path = MODEL_FILES["eval_conservative" if kind.endswith("conservative") else "eval_refined"]
        if not path.is_file():
            raise RuntimeError("Dense canary exited but final checkpoint missing")
        return {"checkpoint_sha256": sha(path), "path": str(path)}
    if kind == "sft":
        p = RUNS / RUN_NAMES["sft"] / "canary48" / "receipt.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        out = MODEL_FILES["eval_sft"]
        if (r.get("state") != "COMPLETE" or r.get("steps_target") != 48 or
            sha(out) != r["final_checkpoint_sha256"]):
            raise RuntimeError("SFT canary completed with an invalid receipt")
        return {"checkpoint_sha256": r["final_checkpoint_sha256"], "path": str(out)}
    if kind.startswith("eval_"):
        p = EVAL_DIRS[kind]/"receipt.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        if (r.get("locked_full_48x128_complete") is not True or
            r.get("n_prompts") != 48 or r.get("max_new_tokens") != 128):
            raise RuntimeError("Missing complete locked 48x128 model output")
        return {"eval_receipt_sha256": sha(p), "eval_root": str(EVAL_DIRS[kind])}
    if kind == "paired":
        p = PAIR_REPORT
        r = json.loads(p.read_text(encoding="utf-8"))
        if (not r["locked_full_48x128_comparison"] or
            r["can_promote_model_quality"] or r["human_factual_review_completed"]):
            raise RuntimeError("Missing unpromoted human-review paired result")
        return {"paired_sha256": sha(p), "path": str(p)}
    raise RuntimeError("Unexpected result type")


def adopt_existing_dense_canaries() -> dict:
    """No retraining: validate both exact pinned runs before marking successful.

    An existing directory alone is NEVER evidence of success. Verify immutable
    full training contracts, progress terminal hashes and checkpoint contents.
    Operates under the same exclusive local queue lock as the worker.
    """
    from experiments.t64_quality.train_english_facts_matched_v1 import (
        RECIPE, load_recipe, contract, contract_digest,
    )
    import torch
    with exclusive_lock():
        state_file = Q / "state.json"
        state = inspect_state(state_file)
        jobs = state["jobs"]
        if jobs[0]["state"] not in ("failed", "queued") or jobs[1]["state"] != "queued":
            raise RuntimeError("Cannot adopt: queue state no longer represents the two completed canaries")
        recipe = load_recipe()
        verified = {}
        for arm in ("conservative", "refined"):
            folder = RUNS / f"canary48_{arm}_seed1996"
            if folder.is_symlink() or not folder.is_dir():
                raise RuntimeError("Missing intact pre-existing canary run")
            cfile, progress = folder/"training_contract.json", folder/"progress.jsonl"
            latest, final = folder/"latest.pt", folder/"final.pt"
            if any(not p.is_file() or p.is_symlink() for p in (cfile,progress,latest,final)):
                raise RuntimeError("A prior canary is missing a required receipt or checkpoint")
            saved = json.loads(cfile.read_text(encoding="utf-8"))
            expected = contract(recipe,arm,"canary48",RECIPE,TOKENIZER)
            if saved != expected:
                raise RuntimeError("Prior completed canary does NOT match current source/geometry/runner")
            last = json.loads(progress.read_text(encoding="utf-8").splitlines()[-1])
            final_sha, latest_sha = sha(final), sha(latest)
            if (last.get("event") != "TRAIN" or last.get("step") != 48
                    or last.get("tokens_seen") != 48*8192
                    or last.get("qat_enabled") is not True
                    or last.get("final_sha256") != final_sha
                    or last.get("latest_sha256") != latest_sha):
                raise RuntimeError("Prior 48-step progress/checkpoint hashes failed")
            ck = torch.load(final,map_location="cpu",weights_only=True)
            if (ck.get("arch") != "t64cs_hybrid"
                    or ck.get("arch_config") != recipe["model"]
                    or ck.get("step") != 48 or ck.get("tokens_seen") != 48*8192
                    or ck.get("qat_enabled") is not True
                    or ck.get("contract_sha256") != contract_digest(expected)):
                raise RuntimeError("Prior checkpoint architecture, QAT or run contract differs")
            if not ck.get("model_state_dict"):
                raise RuntimeError("Prior checkpoint has no trained model weights")
            verified[arm] = {
                "checkpoint_sha256":final_sha,
                "latest_checkpoint_sha256":latest_sha,
                "training_contract_sha256":sha(cfile),
                "steps":48,"trained_before_queue_creation":True,
            }
        for row,arm in zip(jobs[:2],("conservative","refined")):
            row["state"] = "succeeded"
            row["receipt"] = verified[arm]
            row["adopted_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            row["failure_resolved"] = "Independent exact prior-completion verification; no overwrite"
        atomic_write(state_file,state)
        print(json.dumps(verified,indent=2,sort_keys=True))
        return verified


def tick(*, dry_run: bool = False):
    if not (Q/"state.json").is_file():
        raise RuntimeError("Queue not initialized; use --initialize")
    with exclusive_lock():
        path = Q/"state.json"
        state = inspect_state(path)
        by_id = {r["id"]: r for r in state["jobs"]}
        if any(row["state"] in ("running", "failed") for row in state["jobs"]):
            print("HALTED: prior job running/failed; require explicit operator review")
            return 3
        next_job = None
        for row in state["jobs"]:
            if row["state"] != "queued":
                continue
            if all(by_id[name]["state"] == "succeeded" for name in row["dependencies"]):
                next_job = row
                break
        if next_job is None:
            print("NO ELIGIBLE JOB; next stages are human-review gated or complete")
            return 0
        kind = next_job["kind"]
        try:
            resources, blockers = available_resources() if kind != "paired" else ({}, [])
        except Exception as exc:
            print(f"ADMISSION UNAVAILABLE: {exc}; no job state altered")
            return 2
        if blockers:
            print(json.dumps({"admitted": False, "job": next_job["id"],
                              "resources": resources, "blockers": blockers}))
            return 2
        argv = commands(kind)
        print(json.dumps({"candidate": next_job["id"], "admitted": True,
                          "command": argv, "resources": resources}), flush=True)
        if dry_run:
            return 0
        if (Q/"logs"/(next_job["id"] + ".log")).exists():
            raise RuntimeError("Previous log exists; refusing auto-retry")
        next_job["state"] = "running"
        next_job["attempts"] += 1
        next_job["started_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        next_job["admission_resources"] = resources
        atomic_write(path, state)
        os.environ["OMP_NUM_THREADS"] = "4"
        os.environ["MKL_NUM_THREADS"] = "4"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["PYTHONPATH"] = str(REPO)
        with (Q/"logs"/(next_job["id"] + ".log")).open("x", encoding="utf-8") as log:
            result = subprocess.run(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        next_job["exit_code"] = result.returncode
        next_job["completed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            if result.returncode:
                raise RuntimeError(f"Child exit code {result.returncode}")
            next_job["receipt"] = complete_receipt(kind)
            next_job["state"] = "succeeded"
            print("SUCCEEDED", next_job["id"], json.dumps(next_job["receipt"]))
        except Exception as exc:
            next_job["state"] = "failed"
            next_job["failure"] = repr(exc)
            print("FAILED / QUEUE HALTED", next_job["id"], repr(exc))
        atomic_write(path, state)
        return 0 if next_job["state"] == "succeeded" else 4


def plan_readonly() -> dict:
    """Explain next eligible queue action without acquiring worker.lock or writing state.

    This plan does not assess GPU admission or authorize an execution.
    """
    path = Q / "state.json"
    state = inspect_state(path)
    by_id = {j["id"]: j for j in state["jobs"]}
    halted = any(row["state"] in ("running", "failed") for row in state["jobs"])
    candidate = None
    if not halted:
        for row in state["jobs"]:
            if row["state"] != "queued":
                continue
            if all(by_id[dep]["state"] == "succeeded" for dep in row["dependencies"]):
                candidate = row
                break
    return {
        "mode": "plan-readonly",
        "queue": "english_facts_v1",
        "queue_state_sha256": sha(path),
        "halted": halted,
        "next_job": (
            {"id": candidate["id"], "kind": candidate["kind"], "attempts": candidate["attempts"]}
            if candidate else None
        ),
        "queue_state_touched": False,
        "worker_lock_acquired": False,
        "gpu_admission_run": False,
        "training_launched": False,
        "warning": "Eligibility projection only; no GPU/lease or checkpoint verification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--initialize", action="store_true")
    options.add_argument("--status", action="store_true")
    options.add_argument("--source-preflight", action="store_true",
                         help="verify a pinned source release without reading or modifying queue state")
    options.add_argument("--plan-readonly", action="store_true",
                         help="project the next job without queue mutation or GPU admission")
    options.add_argument("--tick", action="store_true")
    options.add_argument("--dry-run", action="store_true")
    options.add_argument("--adopt-verified-prior-canaries", action="store_true")
    args = parser.parse_args()
    _source_proof = (verify_bound_source(_QUEUE_RELEASE_BINDING, full=True)
                     if _QUEUE_RELEASE_BINDING is not None else None)
    if args.source_preflight:
        if _source_proof is None:
            raise RuntimeError("--source-preflight requires explicit pinned source environment")
        print(json.dumps({"mode": "source-preflight", "queue": "english_facts_v1",
                          **_source_proof, "sample_command": commands("dense_conservative"),
                          "queue_state_touched": False, "gpu_admission_run": False}, sort_keys=True))
        return
    if args.plan_readonly:
        if _source_proof is None:
            raise RuntimeError("--plan-readonly requires explicit pinned source environment")
        print(json.dumps({**_source_proof, **plan_readonly()}, sort_keys=True))
        return
    if args.dry_run and _QUEUE_RELEASE_BINDING is not None:
        raise RuntimeError("Pinned-source --dry-run may modify queue state; use --plan-readonly")
    if sys.platform != "win32" or os.name != "nt":
        raise RuntimeError("Native WRX80 Windows required")
    if args.initialize:
        Q.mkdir(parents=True, exist_ok=True)
        (Q/"logs").mkdir(exist_ok=True)
        state = Q/"state.json"
        if state.exists() or state.is_symlink():
            raise FileExistsError("Queue already registered: use --status")
        atomic_write(state, initial_state())
        print(json.dumps({"initialized": True, "path": str(state),
                          "jobs": len(initial_state()["jobs"])}, indent=2))
        return
    if args.adopt_verified_prior_canaries:
        adopt_existing_dense_canaries()
        return
    if args.status:
        state = inspect_state(Q/"state.json")
        print(json.dumps([{"id": j["id"], "state": j["state"],
                           "attempts": j["attempts"]} for j in state["jobs"]],indent=2))
        return
    raise SystemExit(tick(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
