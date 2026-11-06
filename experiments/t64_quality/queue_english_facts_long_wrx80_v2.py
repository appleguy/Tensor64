#!/usr/bin/env python3
"""Durable serial native-Windows CUDA queue for long (1.0B-token) English/facts studies.

Human promotion: owner session goal 2026-10-13 ("properly sized native-Windows CUDA
experiments, >=0.5-1B tokens ... first a fully trained dense baseline").

Reuses the v1 queue's SHA, atomic-write and heavy-process helpers. State is separate
(never touches queue/english_facts_20261014). One GPU job at a time; each training
job is followed by the locked 48x128 evaluation of its final checkpoint, and a receipt
carrying the checkpoint SHA256. No persona or code data; refined v2 corpus with the
SHA-pinned locked-eval document exclusion applied inside train_t64cs.py.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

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

from experiments.t64_quality import queue_english_facts_wrx80_v1 as v1  # noqa: E402
from experiments.t64_quality.queue_english_facts_wrx80_v1 import (  # noqa: E402
    sha, atomic_write, exclusive_lock as _v1_lock_unused, HEAVY_PROCESSES, GIB, PYTHON, TOKENIZER, EVALS, RUNS,
)

if _QUEUE_RELEASE_BINDING is not None:
    _expected_v1 = REPO / "experiments/t64_quality/queue_english_facts_wrx80_v1.py"
    if (os.path.normcase(str(Path(v1.__file__).absolute()))
            != os.path.normcase(str(_expected_v1))):
        raise RuntimeError("Mixed queue source: v1 imported from a different checkout")
    if (v1._QUEUE_RELEASE_BINDING is None
            or v1._QUEUE_RELEASE_BINDING["receipt_pin"] != _QUEUE_RELEASE_BINDING["receipt_pin"]):
        raise RuntimeError("Mixed queue source-release pins")

VCVARS64 = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")

Q = ROOT / "queue" / "english_facts_long_20261013"
TOKENIZER_DIR = TOKENIZER.parent
CORPUS = Path(r"E:\Tensor64\corpus-cache\compiled")
V2_ROOT = CORPUS / "english_facts_refined_v2"
DATA_DIR = ROOT / "data_nr"  # required by CLI; unused by the v2 sampler
DATE = "20261013"
SCHEMA = "t64-English-facts-WRX80-long-serial-queue-v2"

GPU_FREE_MIN = 16384
# WRX80 has several GPUs since 2026-10-17; the queue owns one (nvidia-smi index, default 0) and pins children to it.
QUEUE_GPU = os.environ.get("T64_QUEUE_GPU", "0")
T_FREE_MIN = 5 * GIB
E_FLOOR = 20 * GIB      # read-only guard; this queue never writes to E:. Owner 2026-10-14: lowered 40->20 GiB after a 16 GB inference model landed on E:
MAX_ATTEMPTS = 3        # includes automatic resume after interruption

# 7630 steps x 131072 tokens/step = 1.0B tokens. batch*accum*seq must stay 131072.
STEPS = 7630
SEQ = 256
BATCH = 64
ACCUM = 8
assert BATCH * ACCUM * SEQ == 131072

_BASE = {"core_resident": False, "d_model": 512, "head_dim": 64, "n_heads": 8, "n_kv_heads": 2,
         "kv_share_loops": True, "use_engram": False, "use_moe": False}
JOBS = [
    ("L10_g11", dict(_BASE, n_groups=2, n_physical_layers=3, loops=2, shared_ffn_hidden=1792)),
    ("L20_g3", dict(_BASE, n_groups=2, n_physical_layers=2, loops=3, shared_ffn_hidden=2304)),
    ("L30_resident_core", dict(_BASE, n_groups=1, n_physical_layers=3, loops=4, shared_ffn_hidden=1024,
                               core_resident=True)),
    ("L35_resident_core_big_int3", dict(_BASE, n_groups=1, n_physical_layers=3, loops=4, shared_ffn_hidden=1792,
                                        core_resident=True)),
    ("L40_unique12", dict(_BASE, n_groups=2, n_physical_layers=6, loops=1, shared_ffn_hidden=1792)),
    ("L50_g11_noloop", dict(_BASE, n_groups=2, n_physical_layers=3, loops=1, shared_ffn_hidden=1792)),
    ("L60_g3_int3", dict(_BASE, n_groups=2, n_physical_layers=2, loops=3, shared_ffn_hidden=2304)),
]
QAT_BITS = {"L35_resident_core_big_int3": 3, "L60_g3_int3": 3}
TERMINAL = ("succeeded", "failed", "skipped")
APPENDED = Q / "appended_jobs.json"   # sidecar written by --append-jobs; merged into state by the next tick
PRIORITY = Q / "priority.json"        # sidecar written by --set-priority: ordered list of job ids, read at tick time
PAUSE = Q / "pause.json"              # sidecar: {"owner": str, "until": ISO time, ["reason": str]}; while until is in the future tick admits NO new job (a running worker is never touched)
SKIP = Q / "skip.json"                # sidecar written by --skip: job ids to skip; applied to still-queued rows at tick time
LANES = [QUEUE_GPU]                   # default single lane = QUEUE_GPU; behavior and state unchanged unless enabled
LANES_FILE = Q / "lanes.json"         # sidecar written by --set-lanes: {"lanes": ["0", "1"]}; read at tick time
EXTRA_ARCH: dict = {}                  # jid -> arch for appended jobs (filled by register_appended)
EXTRA_QAT_BITS: dict = {}
EXTRA_KEEP_CKPTS: dict = {}            # jid -> --keep-ckpts override (disk-heavy appended jobs)
DEPTH_EVAL: dict = {}                  # appended depth-sweep eval id -> {"of": train job id, "depth": int}
SFT_JOBS: dict = {}                    # appended SFT train job id -> {"base": train job id}
DPO_JOBS: dict = {}                    # appended DPO train job id -> pinned SFT base + pair run config
IFEVAL_EXT_FIXTURE = REPO / "experiments/t64_quality/ifeval_en_ext_v1.jsonl"   # 197 held-out official prompts (077bf7a)
IFEVAL_EXT_PROMPTS = 197
VARIANT_EVAL: dict = {}                # appended eval-variant id -> {"of": train job id, "decoding": "sampled"}
FACTUAL_EVAL: dict = {}                # appended factual-likelihood eval id -> {"of": train job id, ["checkpoint_step": N]}
BPB_EVAL: dict = {}                    # appended bits-per-byte eval id -> {"of": train job id, pinned sample paths}
EXTRA_TRAIN: dict = {}                 # jid -> per-job train overrides, including optional LR schedule
TRAIN_KEYS = {"steps": int, "warmup": int, "qat_start_frac": float, "ckpt_every": int, "val_every": int,
              "max_exposure": float, "engram_lr_mult": float, "wsd_cooldown_frac": float,
              "fact_exposure_mult": float, "muon_lr_mult": float, "seed": int}
# Optional non-numeric train overrides: data mix, schedule choice, extra roots, per-family exposure caps.
TRAIN_STR_KEYS = {"mix", "family_max_exposure", "policy_exclusion_sha256", "policy_exclusion_list", "lr_schedule",
                  "general_root", "general_view_train", "general_view_val", "tokenizer", "v2_corpus_root",
                  "locked_eval_audit_root", "locked_eval_recipe", "training_order_file", "python", "compile_mode", "compile", "optimizer"}
TRAIN_COMPILE = {"off", "block", "model"}
TRAIN_LIST_KEYS = {"extra_corpus_roots"}
TRAIN_INT_LIST_KEYS = {"extra_ckpt_steps"}
DEFAULT_MIX = "general=0.92,reasoning=0.08"
POLICY_EXCLUSION_LIST = ROOT / "policy" / "policy_exclusions_refined_v3_v1.json"  # refined_v3 view: SHA-pinned per job (T:, never E:)
SFT_DATA = ROOT / "data_sft_english_ef128_disjoint_v5"
SFT_STEPS = 2336                       # ~1.00 epoch of SFT v5 real positions at 64x8x256 per step


def run_dir(jid: str) -> Path:
    return RUNS / f"longq_{jid}_{DATE}"


def steps_of(jid: str) -> int:
    return EXTRA_TRAIN.get(jid, {}).get("steps", STEPS)


def eval_ckpt(jid: str) -> Path:
    """Checkpoint a factual eval scores: final.pt, or ckpt_step_<checkpoint_step>.pt when that optional field is set."""
    fe = FACTUAL_EVAL.get(jid)
    cs = fe.get("checkpoint_step") if fe else None
    return run_dir(fe["of"] if fe else _eval_of(jid) or jid) / ("final.pt" if cs is None else f"ckpt_step_{cs}.pt")


def eval_dir(jid: str) -> Path:
    if jid in BPB_EVAL:
        return EVALS / f"longq_{BPB_EVAL[jid]['of']}_bpb_v1_{DATE}"
    if jid in FACTUAL_EVAL:
        spec = FACTUAL_EVAL[jid]
        cs = spec.get("checkpoint_step")
        step_suffix = "" if cs is None else f"_step{cs}"
        diag_suffix = eval_diagnostic_suffix(spec)
        return EVALS / f"longq_{spec['of']}_factual_likelihood_v1{step_suffix}{diag_suffix}_{DATE}"
    if jid in DEPTH_EVAL:
        return EVALS / f"longq_{DEPTH_EVAL[jid]['of']}_depth{DEPTH_EVAL[jid]['depth']}_48x128_{DATE}"
    if jid in VARIANT_EVAL:
        spec = VARIANT_EVAL[jid]
        diag_suffix = eval_diagnostic_suffix(spec)
        if spec["decoding"] == "ifeval_lite":
            seed_suffix = "" if spec.get("seed", 1996) == 1996 else f"_seed{spec['seed']}"
            fixture_name = "ifeval_ext_v1" if spec.get("fixture") == "ext" else "ifeval_lite_v1"
            return EVALS / f"longq_{spec['of']}_{fixture_name}{diag_suffix}{seed_suffix}_{DATE}"
        return EVALS / f"longq_{spec['of']}_48x128_{spec['decoding']}{diag_suffix}_{DATE}"
    return EVALS / f"longq_{jid}_48x128_{DATE}"


def eval_diagnostic_suffix(spec: dict) -> str:
    """Stable output-directory suffix for non-default eval-only model variants."""
    parts = []
    if spec.get("engram_mute"):
        parts.append("engram_muted")
    if spec.get("head_fp16"):
        parts.append("head_fp16")
    return "" if not parts else "_" + "_".join(parts)


def initial_state() -> dict:
    jobs, prev = [], None
    for jid, arch in JOBS:
        for kind, suffix in (("train", ""), ("eval", "_eval")):
            name = jid + suffix
            deps = [prev] if prev else []
            if kind == "eval":
                deps = [jid]
            jobs.append({"id": name, "dependencies": deps, "kind": kind, "run": jid,
                         "state": "queued", "attempts": 0})
            prev = name
    return {"schema": SCHEMA, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "owner_rule": "Single CUDA job; no inference displacement; human-promoted long dense studies",
            "tokens_per_job": STEPS * 131072, "jobs": jobs}


def inspect_state(path: Path) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    exp = initial_state()
    n = len(exp["jobs"])
    if state.get("schema") != SCHEMA or [j["id"] for j in state["jobs"][:n]] != [j["id"] for j in exp["jobs"]]:
        raise RuntimeError("Queue identity/order changed")
    ext = {"jobs": [dict(j) for j in exp["jobs"]], "appended": {}}
    # atomic_write uses sort_keys, so dict order is alphabetical (L100 < L70): replay in job-row order
    app = state.get("appended", {})
    for jid in sorted(app, key=lambda k: next((i for i, r in enumerate(state["jobs"]) if r["id"] == k), len(state["jobs"]))):
        append_rows(ext, dict(app[jid], id=jid))
    ext_ids = [j["id"] for j in ext["jobs"][n:]]
    if [j["id"] for j in state["jobs"][n:]] != ext_ids:
        raise RuntimeError("Appended jobs do not match their recorded entries")
    for row, base in zip(state["jobs"][n:], ext["jobs"][n:]):
        if row["kind"] != base["kind"] or row["dependencies"] != base["dependencies"]:
            raise RuntimeError("Appended job dependencies or types changed")
    register_appended(state)
    for row, base in zip(state["jobs"][:n], exp["jobs"]):
        if row["kind"] != base["kind"] or row["dependencies"] != base["dependencies"]:
            raise RuntimeError("Queue dependencies or types changed")
    return state


def lock():
    # v1's exclusive_lock is bound to v1's Q; replicate against this queue.
    import contextlib

    @contextlib.contextmanager
    def cm():
        with (Q / "worker.lock").open("a+b") as f:
            f.seek(0, 2)
            if f.tell() == 0:
                f.write(b"1"); f.flush()
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError("Another long-queue worker owns the singleton lock") from exc
                try:
                    yield
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RuntimeError("Another long-queue worker owns the singleton lock") from exc
                try:
                    yield
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return cm()


def own_process_tree(procs: list, root: int) -> set:
    """PIDs of `root` and all its descendants. With lanes, jobs this tick process launched on other lanes are its own
    children (venv launcher -> python -> trainer), not competing GPU work, so admission must not count them."""
    children = {}
    for it in procs:
        children.setdefault(int(it.get("ParentProcessId") or 0), []).append(int(it["ProcessId"]))
    seen, stack = set(), [int(root)]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return seen


def admission(gpu: str = None, lane: str = None):
    if os.name != "nt":
        raise RuntimeError("Native Windows only")
    if _QUEUE_RELEASE_BINDING is not None:
        verify_bound_source(_QUEUE_RELEASE_BINDING, full=True)
    elif subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"], text=True, timeout=20).strip() != "main":
        raise RuntimeError("Non-main checkout")
    for p in (PYTHON, TOKENIZER, V2_ROOT):
        if not p.exists():
            raise RuntimeError(f"Missing pinned path {p}")
    t_free, e_free = shutil.disk_usage(ROOT).free, shutil.disk_usage(CORPUS).free
    target_gpu = str(lane if lane is not None else (gpu if gpu is not None else QUEUE_GPU))
    data = subprocess.check_output(["nvidia-smi", "-i", target_gpu, "--query-gpu=memory.free,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True, timeout=20).strip().splitlines()
    if len(data) != 1:
        raise RuntimeError(f"Expected exactly one CUDA device for queue GPU {target_gpu}")
    gpu_free, gpu_used, util = [int(x) for x in data[0].split(",")]
    p = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"],
                       text=True, capture_output=True, check=True, timeout=35)
    procs = json.loads(p.stdout) if p.stdout.strip() else []
    procs = [procs] if isinstance(procs, dict) else procs
    own = own_process_tree(procs, os.getpid()) | {os.getppid()}
    active = []
    for it in procs:
        if int(it["ProcessId"]) in own:
            continue
        name, cmd = str(it.get("Name") or "").lower(), str(it.get("CommandLine") or "").lower()
        if name in ("powershell.exe", "cmd.exe", "pwsh.exe"):
            continue
        if any(t in cmd + " " + name for t in HEAVY_PROCESSES):
            # Owner 2026-10-14: CPU-only inference servers (e.g. WRX80 CPU Qwen) must not block the queue.
            # An inference server counts only when the GPU actually holds memory (WDDM hides per-process VRAM).
            if "llama" in name and gpu_used < 1024:
                continue
            active.append({"pid": int(it["ProcessId"]), "name": name})
    reasons = []
    if gpu_free < GPU_FREE_MIN:
        reasons.append(f"GPU free {gpu_free} MiB < {GPU_FREE_MIN}")
    if util >= 60:
        reasons.append(f"GPU utilization {util}% >= 60%")
    if e_free < E_FLOOR:
        reasons.append(f"E: below protected {E_FLOOR // GIB} GiB floor")
    if t_free < T_FREE_MIN:
        reasons.append("T: free < 5 GiB")
    if active:
        reasons.append(f"Competing GPU/inference process: {active}")
    return {"lane": target_gpu, "gpu": target_gpu, "gpu_free_mib": gpu_free, "gpu_used_mib": gpu_used, "gpu_util_pct": util,
            "e_free_gib": round(e_free / GIB, 2), "t_free_gib": round(t_free / GIB, 2),
            "active_heavy_processes": active}, reasons


def arch_of(jid: str) -> dict:
    return EXTRA_ARCH[jid] if jid in EXTRA_ARCH else dict(JOBS)[jid]


def qat_bits_of(jid: str) -> int:
    return EXTRA_QAT_BITS.get(jid, QAT_BITS.get(jid, 4))


def register_appended(state: dict) -> None:
    for jid, ent in state.get("appended", {}).items():
        if "depth_eval" in ent:
            DEPTH_EVAL[jid] = ent["depth_eval"]
            continue
        if "eval_variant" in ent:
            VARIANT_EVAL[jid] = ent["eval_variant"]
            continue
        if "factual_eval" in ent:
            FACTUAL_EVAL[jid] = ent["factual_eval"]
            continue
        if "bpb_eval" in ent:
            BPB_EVAL[jid] = ent["bpb_eval"]
            continue
        if "sft" in ent:
            SFT_JOBS[jid] = ent["sft"]
            continue
        if "dpo" in ent:
            DPO_JOBS[jid] = ent["dpo"]
            continue
        EXTRA_ARCH[jid] = ent["arch"]
        if "train" in ent:
            EXTRA_TRAIN[jid] = ent["train"]
        if "qat_bits" in ent:
            EXTRA_QAT_BITS[jid] = ent["qat_bits"]
        if "keep_ckpts" in ent:
            EXTRA_KEEP_CKPTS[jid] = ent["keep_ckpts"]


def validate_append_entry(ent: dict, taken: set) -> None:
    if not isinstance(ent, dict) or not isinstance(ent.get("id"), str) or not ent["id"].replace("_", "").isalnum():
        raise ValueError("each appended job needs an alphanumeric/underscore id")
    if ent["id"] in taken or ent["id"] + "_eval" in taken:
        raise ValueError("job id already exists: " + ent["id"])
    if "depth_eval" in ent:  # eval-only job: {"of": <train job id>, "depth": int}; no arch/blocked
        de = ent["depth_eval"]
        if (not isinstance(de, dict) or set(de) != {"of", "depth"} or not isinstance(de["of"], str)
                or not isinstance(de["depth"], int) or isinstance(de["depth"], bool) or not 1 <= de["depth"] <= 16):
            raise ValueError("depth_eval must be {of: str, depth: 1..16}")
        if de["of"] not in taken:
            raise ValueError("depth_eval target train job unknown: " + de["of"])
        if set(ent) - {"id", "depth_eval", "description"}:
            raise ValueError("depth_eval entries take only id, depth_eval, description")
        return
    if "eval_variant" in ent:  # extra eval of an appended/queued train job's final checkpoint with a decoding variant
        ev = ent["eval_variant"]
        if (not isinstance(ev, dict) or not {"of", "decoding"} <= set(ev)
                or set(ev) - {"of", "decoding", "engram_mute", "head_fp16", "seed", "fixture"} or not isinstance(ev["of"], str)
                or ev["decoding"] not in ("sampled", "ifeval_lite")):
            raise ValueError("eval_variant must be {of: str, decoding: 'sampled' | 'ifeval_lite'}")
        if (any(k in ev and not isinstance(ev[k], bool) for k in ("engram_mute", "head_fp16"))
                or ev.get("engram_mute", False) and ev.get("head_fp16", False)):
            raise ValueError("eval_variant diagnostic flags must be bool and may change only one eval variable")
        if "seed" in ev and (ev["decoding"] != "ifeval_lite" or type(ev["seed"]) is not int):
            raise ValueError("eval_variant seed (int) applies only to decoding 'ifeval_lite'")
        if "fixture" in ev and (ev["decoding"] != "ifeval_lite" or ev["fixture"] != "ext"):
            raise ValueError("eval_variant fixture applies only to decoding 'ifeval_lite' and must be 'ext'")
        if ev["of"] not in taken:
            raise ValueError("eval_variant target train job unknown: " + ev["of"])
        if set(ent) - {"id", "eval_variant", "description"}:
            raise ValueError("eval_variant entries take only id, eval_variant, description")
        return
    if "factual_eval" in ent:  # likelihood-based factual eval (eval_factual_likelihood_v1.py) of a train/SFT job's final.pt
        fe = ent["factual_eval"]
        cs = fe.get("checkpoint_step") if isinstance(fe, dict) else None
        if (not isinstance(fe, dict) or not set(fe) <= {"of", "checkpoint_step", "engram_mute", "head_fp16", "tokenizer", "normalization_unit"} or "of" not in fe or not isinstance(fe["of"], str)
                or ("checkpoint_step" in fe and (not isinstance(cs, int) or isinstance(cs, bool) or cs < 1))):
            raise ValueError("factual_eval must be {of: str, [checkpoint_step: positive int]}")
        if (any(k in fe and not isinstance(fe[k], bool) for k in ("engram_mute", "head_fp16"))
                or fe.get("engram_mute", False) and fe.get("head_fp16", False)):
            raise ValueError("factual_eval diagnostic flags must be bool and may change only one eval variable")
        if fe["of"] not in taken:
            raise ValueError("factual_eval target train job unknown: " + fe["of"])
        if "tokenizer" in fe and (not isinstance(fe["tokenizer"], str) or not fe["tokenizer"]):
            raise ValueError("factual_eval tokenizer must be a nonempty path")
        if fe.get("normalization_unit", "tokens") not in ("tokens", "bytes", "chars"):
            raise ValueError("factual_eval normalization_unit must be tokens, bytes, or chars")
        if set(ent) - {"id", "factual_eval", "description"}:
            raise ValueError("factual_eval entries take only id, factual_eval, description")
        return
    if "bpb_eval" in ent:
        be=ent["bpb_eval"]
        allowed={"of","tokenizer","val_windows","g1_windows"}
        if (not isinstance(be,dict) or not allowed<=set(be) or set(be)-allowed
                or any(not isinstance(be[k],str) or not be[k] for k in allowed)):
            raise ValueError("bpb_eval must pin of, tokenizer, val_windows, and g1_windows paths")
        if be["of"] not in taken:
            raise ValueError("bpb_eval target train job unknown: "+be["of"])
        if set(ent)-{"id","bpb_eval","description"}:
            raise ValueError("bpb_eval entries take only id, bpb_eval, description")
        return
    if "sft" in ent:  # SFT v5 job initialised from the final checkpoint of an existing train job
        sf = ent["sft"]
        if (not isinstance(sf, dict) or "base" not in sf or not isinstance(sf["base"], str)
                or not set(sf) <= {"base", "data_dir", "data_manifest_sha256", "steps"}
                or ("data_dir" in sf) != ("data_manifest_sha256" in sf)
                or ("data_dir" in sf and (not isinstance(sf["data_dir"], str) or not sf["data_dir"].replace("_", "").isalnum()
                                          or not isinstance(sf["data_manifest_sha256"], str)
                                          or len(sf["data_manifest_sha256"]) != 64
                                          or any(c not in "0123456789abcdef" for c in sf["data_manifest_sha256"])))
                or ("steps" in sf and (not isinstance(sf["steps"], int) or isinstance(sf["steps"], bool) or not 1 <= sf["steps"] <= 20000))):
            raise ValueError("sft must be {base: <train job id>, [data_dir + data_manifest_sha256 (pinned SFT corpus under T:\\z-scratch\\t64q1)], [steps]}")
        if sf["base"] not in taken:
            raise ValueError("sft base train job unknown: " + sf["base"])
        if set(ent) - {"id", "sft", "description"}:
            raise ValueError("sft entries take only id, sft, description")
        return
    if "dpo" in ent:
        dpo = ent["dpo"]
        allowed = {"base", "pairs", "pairs_sha256", "beta", "lr", "epochs", "batch_size", "warmup"}
        if (not isinstance(dpo, dict) or not {"base", "pairs", "pairs_sha256", "beta", "lr", "epochs"} <= set(dpo)
                or set(dpo) - allowed or not isinstance(dpo["base"], str) or not dpo["base"]
                or not isinstance(dpo["pairs"], str) or not dpo["pairs"]
                or not isinstance(dpo["pairs_sha256"], str) or len(dpo["pairs_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in dpo["pairs_sha256"])
                or isinstance(dpo["beta"], bool) or not isinstance(dpo["beta"], (int, float)) or not math.isfinite(dpo["beta"]) or dpo["beta"] <= 0
                or isinstance(dpo["lr"], bool) or not isinstance(dpo["lr"], (int, float)) or not math.isfinite(dpo["lr"]) or dpo["lr"] <= 0
                or isinstance(dpo["epochs"], bool) or not isinstance(dpo["epochs"], (int, float)) or not math.isfinite(dpo["epochs"]) or not 0 < dpo["epochs"] <= 1
                or ("batch_size" in dpo and (type(dpo["batch_size"]) is not int or dpo["batch_size"] < 1))
                or ("warmup" in dpo and (type(dpo["warmup"]) is not int or dpo["warmup"] < 0))):
            raise ValueError("dpo must pin base, pairs SHA, beta, lr, epochs in (0, 1], [batch_size], [warmup]")
        if dpo["base"] not in taken:
            raise ValueError("dpo base job unknown: " + dpo["base"])
        if dpo["base"] not in SFT_JOBS:
            raise ValueError("dpo base must be a registered SFT job: " + dpo["base"])
        if set(ent) - {"id", "dpo", "description"}:
            raise ValueError("dpo entries take only id, dpo, description")
        return
    if not isinstance(ent.get("arch"), dict):
        raise ValueError("arch must be an object")
    if ent.get("qat_bits", 4) not in (3, 4):
        raise ValueError("qat_bits must be 3 or 4")
    if "blocked" in ent and not (isinstance(ent["blocked"], str) and ent["blocked"].startswith("blocked_")):
        raise ValueError("blocked must be a state string starting with blocked_")
    if "keep_ckpts" in ent and (not isinstance(ent["keep_ckpts"], int) or isinstance(ent["keep_ckpts"], bool)
                                or not 0 <= ent["keep_ckpts"] <= 4):
        raise ValueError("keep_ckpts must be an int 0..4")
    if "train" in ent:
        tr = ent["train"]
        if not isinstance(tr, dict):
            raise ValueError("train must be a dict")
        num = {k: v for k, v in tr.items() if k in TRAIN_KEYS}
        if (set(tr) - set(TRAIN_KEYS) - TRAIN_STR_KEYS - TRAIN_LIST_KEYS - TRAIN_INT_LIST_KEYS - {"vc_env", "device_telemetry"}
                or any(isinstance(v, bool) or not isinstance(v, (int, float) if t is float else int) for k, v in num.items() for t in [TRAIN_KEYS[k]])
                or any(v <= 0 for v in num.values())
                or any(not isinstance(tr[k], str) or not tr[k] for k in TRAIN_STR_KEYS & set(tr))
                or any(not isinstance(tr[k], list) or not tr[k] or not all(isinstance(x, str) and x for x in tr[k]) for k in TRAIN_LIST_KEYS & set(tr))):
            raise ValueError("train must be a dict of positive numbers with keys in " + ",".join(sorted(TRAIN_KEYS))
                             + " plus optional str " + ",".join(sorted(TRAIN_STR_KEYS)) + " / list " + ",".join(sorted(TRAIN_LIST_KEYS | TRAIN_INT_LIST_KEYS)))
        if "compile" in tr and (not isinstance(tr["compile"], str) or tr["compile"] not in TRAIN_COMPILE):
            raise ValueError("train.compile must be off, block, or model")
        if tr.get("compile", "off") != "off" and "python" not in tr:
            raise ValueError("train.compile requires train.python because the default interpreter cannot compile")
        if "optimizer" in tr and tr["optimizer"] not in ("adamw", "normuon"):
            raise ValueError("train.optimizer must be adamw or normuon (default adamw; muon needs torch >= 2.9 and is pilot-only)")
        if tr.get("optimizer", "adamw") != "adamw" and tr.get("compile", "off") == "off":
            raise ValueError("train.optimizer normuon is only qualified on the compiled stack (L18c): set train.compile")
        if "muon_lr_mult" in tr and tr.get("optimizer", "adamw") == "adamw":
            raise ValueError("train.muon_lr_mult requires train.optimizer normuon")
        if "vc_env" in tr and not isinstance(tr["vc_env"], bool):
            raise ValueError("train.vc_env must be a bool")
        if "device_telemetry" in tr and not isinstance(tr["device_telemetry"], bool):
            raise ValueError("train.device_telemetry must be a bool")
        view_keys={"general_root","general_view_train","general_view_val"}
        if bool(view_keys & set(tr)) and not view_keys <= set(tr):
            raise ValueError("general_root, general_view_train, and general_view_val must be provided together")
        if "extra_ckpt_steps" in tr:
            extra_steps=tr["extra_ckpt_steps"]
            run_steps=tr.get("steps",STEPS)
            if (not isinstance(extra_steps,list) or
                    any(not isinstance(x,int) or isinstance(x,bool) or not 1<=x<run_steps for x in extra_steps) or
                    len(extra_steps)!=len(set(extra_steps))):
                raise ValueError("extra_ckpt_steps must be unique integers in 1..steps-1")
        if "lr_schedule" in tr and tr["lr_schedule"] not in ("cosine", "wsd"):
            raise ValueError("lr_schedule must be cosine or wsd")
        if "wsd_cooldown_frac" in tr and (
                tr.get("lr_schedule", "cosine") != "wsd"
                or not 0.0 < tr["wsd_cooldown_frac"] <= 1.0):
            raise ValueError("wsd_cooldown_frac requires lr_schedule=wsd and must be in (0, 1]")
        if "fact_exposure_mult" in tr and not math.isfinite(tr["fact_exposure_mult"]):
            raise ValueError("fact_exposure_mult must be finite")
        if tr.get("fact_exposure_mult", 1.0) != 1.0:
            try:
                family_weights = {name: float(value) for name, value in
                                  (part.split("=") for part in tr.get("mix", DEFAULT_MIX).split(","))}
            except (TypeError, ValueError) as exc:
                raise ValueError("fact_exposure_mult requires a valid mix containing facts") from exc
            if (any(not math.isfinite(weight) for weight in family_weights.values())
                    or family_weights.get("facts", 0.0) <= 0
                    or not any(name != "facts" and weight > 0 for name, weight in family_weights.items())):
                raise ValueError("fact_exposure_mult requires positive facts and non-facts families in mix")
    extra = set(ent) - {"id", "arch", "qat_bits", "blocked", "description", "depth_eval", "keep_ckpts", "train"}
    if extra:
        raise ValueError("unknown keys: " + ",".join(sorted(extra)))


def append_rows(state: dict, ent: dict) -> None:
    """Add job rows for one appended entry (chained after the current last row). Mutates state."""
    prev = state["jobs"][-1]["id"] if state["jobs"] else None
    jid = ent["id"]
    state.setdefault("appended", {})[jid] = {k: v for k, v in ent.items() if k != "id"}
    if "depth_eval" in ent or "eval_variant" in ent or "factual_eval" in ent or "bpb_eval" in ent:  # eval-only row; waits on its training job
        of = (ent.get("depth_eval") or ent.get("eval_variant") or ent.get("factual_eval") or ent.get("bpb_eval"))["of"]
        state["jobs"].append({"id": jid, "dependencies": [of], "kind": "eval", "run": jid,
                              "state": "queued", "attempts": 0})
        return
    if "blocked" in ent:  # placeholder: never eligible (tick only runs state == "queued")
        state["jobs"].append({"id": jid, "dependencies": [prev] if prev else [], "kind": "train", "run": jid,
                              "state": ent["blocked"], "attempts": 0, "note": ent.get("description", "")})
        return
    state["jobs"].append({"id": jid, "dependencies": [prev] if prev else [], "kind": "train", "run": jid,
                          "state": "queued", "attempts": 0})
    state["jobs"].append({"id": jid + "_eval", "dependencies": [jid], "kind": "eval", "run": jid,
                          "state": "queued", "attempts": 0})


def merge_appended(state: dict) -> bool:
    """Merge sidecar entries not yet in state. Returns True if state changed."""
    if not APPENDED.is_file():
        return False
    side = json.loads(APPENDED.read_text(encoding="utf-8"))
    changed = False
    for ent in side["jobs"]:
        if ent["id"] in state.get("appended", {}):
            continue
        validate_append_entry(ent, {r["id"] for r in state["jobs"]})
        append_rows(state, ent)
        changed = True
    return changed


def with_factual_evals(entries: list) -> list:
    """Follow every training / SFT entry (not blocked placeholders, not eval-only rows) with an explicit
    '<id>_factual' factual_eval entry. Expansion happens at append time so the recorded entries stay explicit
    (inspect_state replays them) and previously appended jobs are unaffected."""
    out = []
    for ent in entries:
        out.append(ent)
        if not any(k in ent for k in ("depth_eval", "eval_variant", "factual_eval", "blocked")):
            out.append({"id": ent["id"] + "_factual", "factual_eval": {"of": ent["id"]},
                        "description": "factual_likelihood_v1 likelihood eval of " + ent["id"] + " final.pt (auto-added)"})
    return out


def append_jobs(path: Path, with_factual: bool = False) -> dict:
    """Atomically record new jobs in the sidecar only. Never opens state.json or the worker lock,
    so it is safe while a job (or the running worker's end-of-job state write) is in flight."""
    new = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(new, dict):
        new = new.get("jobs", [])
    if with_factual:
        new = with_factual_evals(new)
    state = json.loads((Q / "state.json").read_text(encoding="utf-8"))
    taken = {r["id"] for r in state["jobs"]}
    side = json.loads(APPENDED.read_text(encoding="utf-8")) if APPENDED.is_file() else {"jobs": []}
    taken |= {e["id"] for e in side["jobs"]} | {e["id"] + "_eval" for e in side["jobs"]}
    for ent in new:
        validate_append_entry(ent, taken)
        taken |= {ent["id"], ent["id"] + "_eval"}
        side["jobs"].append(ent)
    atomic_write(APPENDED, side)
    return {"appended": [e["id"] for e in new], "total_sidecar": len(side["jobs"])}


def read_priority() -> list:
    if not PRIORITY.is_file():
        return []
    ids = json.loads(PRIORITY.read_text(encoding="utf-8"))
    if isinstance(ids, dict):
        ids = ids.get("order", [])
    return [i for i in ids if isinstance(i, str)]


def set_priority(path_or_json) -> dict:
    """Atomically write only priority.json (never state.json / lock); safe while a job runs.
    Accepts a JSON file path or an inline JSON list. Unknown ids are kept and ignored until they exist."""
    raw = str(path_or_json)
    ids = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).is_file() else json.loads(raw)
    if isinstance(ids, dict):
        ids = ids.get("order", [])
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("priority must be a list of unique job id strings")
    atomic_write(PRIORITY, {"order": ids})
    return {"priority": ids}


def read_skip() -> list:
    if not SKIP.is_file():
        return []
    ids = json.loads(SKIP.read_text(encoding="utf-8"))
    if isinstance(ids, dict):
        ids = ids.get("skip", [])
    return [i for i in ids if isinstance(i, str)]


def set_skip(path_or_json) -> dict:
    """Atomically write only skip.json (never state.json / lock); safe while a job runs. Unions with existing ids."""
    raw = str(path_or_json)
    ids = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).is_file() else json.loads(raw)
    if isinstance(ids, dict):
        ids = ids.get("skip", [])
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("skip must be a list of job id strings")
    merged = list(dict.fromkeys(read_skip() + ids))
    atomic_write(SKIP, {"skip": merged})
    return {"skip": merged}


def apply_skips(state: dict) -> bool:
    """Under the tick lock: queued rows listed in skip.json (or eval/SFT rows whose dependency is skipped) become
    'skipped' with a reason. Running/terminal rows are never touched. Returns True if state changed."""
    ids = set(read_skip())
    changed = False
    by_id = {r["id"]: r for r in state["jobs"]}
    again = True
    while again:
        again = False
        for r in state["jobs"]:
            if r["state"] != "queued":
                continue
            # an SFT row depends on its BASE job; its chain dependency (previous appended row) is only an ordering hint
            deps = ([SFT_JOBS[r["id"]]["base"]] if r["id"] in SFT_JOBS else
                    [DPO_JOBS[r["id"]]["base"]] if r["id"] in DPO_JOBS else r.get("dependencies", []))
            dep_skipped = (r["kind"] == "eval" or r["id"] in SFT_JOBS or r["id"] in DPO_JOBS) and \
                any(by_id[d]["state"] == "skipped" for d in deps if d in by_id)
            if r["id"] in ids or dep_skipped:
                r["state"] = "skipped"
                r["skip_reason"] = "listed in skip.json" if r["id"] in ids else "dependency skipped"
                r["skipped_utc"] = now()
                changed = again = True
    return changed


def read_lanes() -> list:
    if not LANES_FILE.is_file():
        return list(LANES)
    try:
        data = json.loads(LANES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            raw = data.get("lanes", LANES)
        elif isinstance(data, list):
            raw = data
        else:
            return list(LANES)
        lanes = [str(x) for x in raw if str(x).strip()]
        return lanes if lanes else list(LANES)
    except Exception:
        return list(LANES)


def set_lanes(path_or_json) -> dict:
    """Atomically write only lanes.json (never state.json / lock); safe while a job runs."""
    raw = str(path_or_json)
    data = json.loads(Path(raw).read_text(encoding="utf-8")) if Path(raw).is_file() else json.loads(raw)
    if isinstance(data, dict):
        data = data.get("lanes", [])
    if not isinstance(data, list) or not data or not all(isinstance(x, (str, int)) for x in data):
        raise ValueError("lanes must be a non-empty list of lane IDs")
    lanes = [str(x) for x in data]
    if len(set(lanes)) != len(lanes):
        raise ValueError("lane IDs must be unique")
    atomic_write(LANES_FILE, {"lanes": lanes})
    return {"lanes": lanes}


def _eval_of(jid: str):
    """Train job id an eval-only row (depth sweep / decoding variant) evaluates, else None."""
    if jid in DEPTH_EVAL:
        return DEPTH_EVAL[jid]["of"]
    if jid in VARIANT_EVAL:
        return VARIANT_EVAL[jid]["of"]
    if jid in FACTUAL_EVAL:
        return FACTUAL_EVAL[jid]["of"]
    if jid in BPB_EVAL:
        return BPB_EVAL[jid]["of"]
    return None


def sft_command(jid: str) -> list:
    base_id = SFT_JOBS[jid]["base"]
    base_dir = run_dir(base_id)
    base_ck, base_rc = base_dir / "final.pt", base_dir / "receipt.json"
    if not base_ck.is_file() or base_ck.is_symlink() or not base_rc.is_file():
        raise RuntimeError("SFT base final.pt/receipt.json missing: " + str(base_dir))
    want = json.loads(base_rc.read_text(encoding="utf-8"))["checkpoint_sha256"]
    got = sha(base_ck)
    if got != want:
        raise RuntimeError(f"SFT base checkpoint SHA {got} != receipt {want}")
    sf = SFT_JOBS[jid]
    data_root = (ROOT / sf["data_dir"]) if "data_dir" in sf else SFT_DATA
    pin = ["--pinned-data-manifest-sha256", sf["data_manifest_sha256"]] if "data_dir" in sf else []
    return [str(PYTHON), "-u", str(REPO / "experiments/t64_quality/train_sft_v5_from_base_v1.py"),
            "--data-root", str(data_root), "--base-checkpoint", str(base_ck), "--base-sha256", want, *pin,
            "--save-dir", str(run_dir(jid)), "--steps", str(sf.get("steps", SFT_STEPS)), "--batch-size", str(BATCH),
            "--grad-accum", str(ACCUM), "--seq-len", str(SEQ), "--lr", "3e-4", "--warmup", "100",
            "--min-lr-frac", "0.1", "--weight-decay", "0.01", "--qat-bits", str(qat_bits_of(base_id)),
            "--ckpt-every", "500", "--keep-ckpts", "3", "--seed", "1996"]


def dpo_command(jid: str) -> list:
    spec = DPO_JOBS[jid]
    base_dir = run_dir(spec["base"])
    base_ck, base_rc = base_dir / "final.pt", base_dir / "receipt.json"
    if not base_ck.is_file() or base_ck.is_symlink() or not base_rc.is_file():
        raise RuntimeError("DPO SFT base final.pt/receipt.json missing: " + str(base_dir))
    base_receipt = json.loads(base_rc.read_text(encoding="utf-8"))
    want = base_receipt.get("checkpoint_sha256")
    if not want or sha(base_ck) != want:
        raise RuntimeError("DPO SFT base checkpoint SHA differs from receipt")
    return [str(PYTHON), "-u", str(REPO / "experiments/t64_quality/train_dpo_v1_from_sft_v1.py"),
            "--base-checkpoint", str(base_ck), "--base-sha256", want, "--base-receipt", str(base_rc),
            "--pairs", spec["pairs"], "--pairs-sha256", spec["pairs_sha256"],
            "--save-dir", str(run_dir(jid)), "--beta", str(spec["beta"]), "--lr", str(spec["lr"]),
            "--epochs", str(spec["epochs"]), "--batch-size", str(spec.get("batch_size", 8)),
            "--warmup", str(spec.get("warmup", 100)), "--device", "cuda"]


def effective_order(state: dict, prio: list) -> list:
    """Job rows in scheduling order. Listed ids first (an eval row ranks with its training job, right after it);
    unlisted jobs keep their existing relative order after the listed ones. Empty priority = row order."""
    pos = {jid: i for i, jid in enumerate(prio)}

    def rank(r):
        base = _eval_of(r["id"]) or r["run"]
        return pos.get(base, len(pos))

    return [r for _, r in sorted(enumerate(state["jobs"]), key=lambda t: (rank(t[1]), t[0]))]


def pick_next_for_lane(state: dict, path: Path, lane: str = None, assigned_ids: set = None,
                       *, persist_state: bool = True) -> dict | None:
    """First eligible queued row in effective order for the given lane.
    
    Prefers running a train job's eval companions on the lane that is free first;
    honours priority order, dependencies (evals wait for their train job), skip list.
    """
    if assigned_ids is None:
        assigned_ids = set()
    if lane is None:
        lane = read_lanes()[0] if read_lanes() else QUEUE_GPU
    by_id = {r["id"]: r for r in state["jobs"]}
    prio = read_priority()
    skipped = set(read_skip())
    
    eligible = []
    for r in effective_order(state, prio):
        if r["state"] != "queued" or r["id"] in skipped or r["id"] in assigned_ids:
            continue
        # With a priority list, a train job's chain dependency is only an ordering hint
        # (the priority rank replaces it); eval dependencies on their training job always hold.
        deps = r["dependencies"] if (r["kind"] == "eval" or not prio) else []
        if r["id"] in SFT_JOBS and prio:
            deps = [SFT_JOBS[r["id"]]["base"]]
        if r["id"] in DPO_JOBS and prio:
            deps = [DPO_JOBS[r["id"]]["base"]]
        if any(d in assigned_ids for d in deps):
            continue
        dep = [by_id[d]["state"] for d in deps if d in by_id]
        if r["kind"] == "eval" and any(s in ("failed", "skipped") for s in dep):
            r["state"] = "skipped"
            if persist_state:
                atomic_write(path, state)
            continue
        if all(s == "succeeded" or (r["kind"] == "train" and s in TERMINAL) for s in dep):
            eligible.append(r)
    
    if not eligible:
        return None
    
    # Preference: running a train job's eval companions on the lane that is free first.
    # If this lane ran the training job of an eligible eval companion, prefer it.
    for r in eligible:
        if r["kind"] == "eval":
            base_train_id = _eval_of(r["id"]) or r["run"]
            base_job = by_id.get(base_train_id)
            if base_job and str(base_job.get("lane", QUEUE_GPU)) == str(lane):
                return r
    
    return eligible[0]


def pick_next(state: dict, path: Path):
    """First eligible queued row in effective order (default lane). Backward-compatible helper."""
    return pick_next_for_lane(state, path, lane=QUEUE_GPU, assigned_ids=set())


def command(row: dict) -> list:
    jid = row["run"]
    base = [str(PYTHON), "-u"]
    if row["kind"] == "train" and jid in SFT_JOBS:
        return sft_command(jid)
    if row["kind"] == "train" and jid in DPO_JOBS:
        return dpo_command(jid)
    if row["kind"] == "train":
        tr = EXTRA_TRAIN.get(jid, {})
        if tr.get("compile", "off") != "off" and "python" not in tr:
            raise ValueError("train.compile requires train.python because the default interpreter cannot compile")
        if "python" in tr:
            base = [tr["python"], "-u"]
        cmd = [*base, str(REPO / "experiments/t64_quality/train_t64cs.py"),
                "--data-dir", str(DATA_DIR), "--tokenizer", tr.get("tokenizer", str(TOKENIZER_DIR)),
                "--v2-corpus-root", tr.get("v2_corpus_root", str(V2_ROOT)), "--locked-eval-audit-root", tr.get("locked_eval_audit_root", str(EVALS)),
                "--locked-eval-arm", "refined", "--mix", tr.get("mix", DEFAULT_MIX),
                "--save-dir", str(run_dir(jid)), "--steps", str(steps_of(jid)),
                "--batch-size", str(BATCH), "--grad-accum", str(ACCUM), "--seq-len", str(SEQ),
                "--lr", "1e-3", "--warmup", str(tr.get("warmup", 300)), "--min-lr-frac", "0.1",
                "--qat-start-frac", str(tr.get("qat_start_frac", 0.75)), "--max-exposure", str(tr.get("max_exposure", 3.0)),
                "--arch", json.dumps(arch_of(jid), sort_keys=True),
                "--log-every", "50", "--val-every", str(tr.get("val_every", 500)), "--val-seqs", "64",
                "--ckpt-every", str(tr.get("ckpt_every", 1000)), "--keep-ckpts", str(EXTRA_KEEP_CKPTS.get(jid, 4)), "--no-persona-eval", "--seed", str(tr.get("seed", 1996)),
                "--qat-bits", str(qat_bits_of(jid))] + \
               (["--lr-schedule", tr["lr_schedule"]] if "lr_schedule" in tr else []) + \
               (["--wsd-cooldown-frac", str(tr["wsd_cooldown_frac"])] if "wsd_cooldown_frac" in tr else []) + \
               (["--fact-exposure-mult", str(tr["fact_exposure_mult"])] if "fact_exposure_mult" in tr else []) + \
               (["--engram-lr-mult", str(tr["engram_lr_mult"])] if "engram_lr_mult" in tr else []) + \
               [x for r in tr.get("extra_corpus_roots", []) for x in ("--extra-corpus-root", r)] + \
               (["--family-max-exposure", tr["family_max_exposure"]] if "family_max_exposure" in tr else []) + \
               (["--policy-exclusion-list", tr.get("policy_exclusion_list", str(POLICY_EXCLUSION_LIST)), "--policy-exclusion-sha256", tr["policy_exclusion_sha256"]]
                if "policy_exclusion_sha256" in tr else []) + \
               (["--locked-eval-recipe", tr["locked_eval_recipe"]] if "locked_eval_recipe" in tr else []) + \
               (["--training-order-file", tr["training_order_file"]] if "training_order_file" in tr else []) + \
               (["--general-root", tr["general_root"], "--general-view-train", tr["general_view_train"],
                 "--general-view-val", tr["general_view_val"]] if "general_root" in tr else []) + \
               (["--extra-ckpt-steps", ",".join(str(x) for x in tr["extra_ckpt_steps"])]
                if "extra_ckpt_steps" in tr and tr["extra_ckpt_steps"] else [])
        if "compile" in tr:
            cmd += ["--compile", tr["compile"]]
        if "compile_mode" in tr:
            cmd += ["--compile-mode", tr["compile_mode"]]
        if tr.get("optimizer", "adamw") != "adamw":
            cmd += ["--optimizer", tr["optimizer"]]
            if "muon_lr_mult" in tr:
                cmd += ["--muon-lr-mult", str(tr["muon_lr_mult"])]
        if tr.get("device_telemetry") is True:
            cmd.append("--device-telemetry")
        return cmd
    de = DEPTH_EVAL.get(jid)
    cp = eval_ckpt(jid)
    if not cp.is_file() or cp.is_symlink():
        raise RuntimeError("Missing final checkpoint " + str(cp))
    if jid in FACTUAL_EVAL:
        spec = FACTUAL_EVAL[jid]
        cmd = [*base, str(REPO / "experiments/t64_quality/eval_factual_likelihood_v1.py"),
               "--checkpoint", str(cp), "--tokenizer", str(spec.get("tokenizer", TOKENIZER)), "--device", "cuda", "--label", spec["of"] + ("" if "checkpoint_step" not in spec else "_step%d" % spec["checkpoint_step"]),
               "--out", str(eval_dir(jid) / "factual_likelihood_v1.json")]
        if spec.get("normalization_unit", "tokens") != "tokens":
            cmd += ["--normalization-unit", spec["normalization_unit"]]
        if spec.get("engram_mute"):
            cmd.append("--engram-mute")
        if spec.get("head_fp16"):
            cmd.append("--head-fp16")
        return cmd
    if jid in BPB_EVAL:
        spec=BPB_EVAL[jid]
        return [*base, str(REPO / "experiments/t64_quality/bpb_rescore_v1.py"),
                "--checkpoint", str(cp), "--tokenizer", spec["tokenizer"],
                "--val-windows", spec["val_windows"], "--g1-windows", spec["g1_windows"],
                "--out", str(eval_dir(jid)/"bpb_rescore_v1.json"), "--device", "cuda"]
    if jid in VARIANT_EVAL and VARIANT_EVAL[jid]["decoding"] == "ifeval_lite":
        spec = VARIANT_EVAL[jid]
        cmd = [*base, str(REPO / "experiments/t64_quality/eval_ifeval_lite_v1.py"),
               "--checkpoint", str(cp), "--checkpoint-sha256", sha(cp), "--tokenizer", str(TOKENIZER),
               "--outdir", str(eval_dir(jid)), "--device", "cuda", "--max-new-tokens", "128",
               "--seed", str(spec.get("seed", 1996))]
        if spec.get("fixture") == "ext":
            cmd += ["--fixture", str(IFEVAL_EXT_FIXTURE)]
        if spec.get("engram_mute"):
            cmd.append("--engram-mute")
        if spec.get("head_fp16"):
            cmd.append("--head-fp16")
        return cmd
    if jid in VARIANT_EVAL:
        spec = VARIANT_EVAL[jid]
        cmd = [*base, str(REPO / "experiments/t64_quality/eval_english_facts_sampled_v1.py"),
               "--checkpoint", str(cp), "--checkpoint-sha256", sha(cp), "--tokenizer", str(TOKENIZER),
               "--outdir", str(eval_dir(jid)), "--device", "cuda", "--limit", "48", "--max-new-tokens", "128",
               "--sample-temperature", "0.7", "--top-p", "0.9", "--repetition-penalty", "1.1", "--seed", "1996"]
        if spec.get("engram_mute"):
            cmd.append("--engram-mute")
        if spec.get("head_fp16"):
            cmd.append("--head-fp16")
        return cmd
    if de:
        return [*base, str(REPO / "experiments/t64_quality/eval_english_facts_qat_bits_v1.py"),
                "--checkpoint", str(cp), "--checkpoint-sha256", sha(cp), "--tokenizer", str(TOKENIZER),
                "--outdir", str(eval_dir(jid)), "--device", "cuda", "--limit", "48", "--max-new-tokens", "128",
                "--loops", str(de["depth"]), "--depth-nll-v2-root", str(V2_ROOT),
                "--depth-nll-audit-root", str(EVALS)]
    evaluator = ("eval_english_facts_qat_bits_v1.py" if qat_bits_of(jid) != 4 else "eval_english_facts_checkpoint_v2.py")
    return [*base, str(REPO / "experiments/t64_quality" / evaluator),
            "--checkpoint", str(cp), "--checkpoint-sha256", sha(cp), "--tokenizer",
            str(EXTRA_TRAIN.get(jid, {}).get("tokenizer", TOKENIZER)),
            "--outdir", str(eval_dir(jid)), "--device", "cuda", "--limit", "48", "--max-new-tokens", "128"]


def receipt(row: dict) -> dict:
    jid = row["run"]
    if row["kind"] == "train" and jid in DPO_JOBS:
        d = run_dir(jid)
        final = d / "final.pt"
        training_receipt = d / "dpo_receipt.json"
        if not final.is_file() or not training_receipt.is_file():
            raise RuntimeError("DPO run incomplete: final.pt or dpo_receipt.json missing")
        data = json.loads(training_receipt.read_text(encoding="utf-8"))
        if (data.get("checkpoint_sha256") != sha(final) or data.get("base_checkpoint_sha256") is None
                or data.get("pairs_sha256") != DPO_JOBS[jid]["pairs_sha256"]
                or data.get("qat_on_throughout") is not True):
            raise RuntimeError("DPO run receipt/checkpoint integrity mismatch")
        result = {"checkpoint_sha256": sha(final), "path": str(final), "steps": data["steps"],
                  "dpo_base": DPO_JOBS[jid]["base"], "base_checkpoint_sha256": data["base_checkpoint_sha256"],
                  "pairs_sha256": data["pairs_sha256"], "beta": data["beta"], "lr": data["lr"],
                  "epochs": data["epochs"], "qat_bits": data["qat_bits"],
                  "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        (d / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    if row["kind"] == "train" and jid in SFT_JOBS:
        d = run_dir(jid)
        final = d / "final.pt"
        s = json.loads((d / "sft_receipt.json").read_text(encoding="utf-8"))
        if (not final.is_file() or s["steps"] != SFT_JOBS[jid].get("steps", SFT_STEPS) or s["final_checkpoint_sha256"] != sha(final)
                or s["qat_on_throughout"] is not True or s["fresh_optimizer"] is not True):
            raise RuntimeError("SFT run incomplete or receipt inconsistent")
        r = {"checkpoint_sha256": sha(final), "path": str(final), "steps": s["steps"], "sft_base": SFT_JOBS[jid]["base"],
             "base_checkpoint_sha256": s["base_checkpoint_sha256"], "sft_data_manifest_sha256": s["sft_data_manifest_sha256"],
             "context_positions_seen": s["context_positions_seen"], "supervised_tokens_seen": s["supervised_tokens_seen"],
             "baseline_heldout_assistant_nll": s["baseline_heldout_assistant_nll"],
             "final_heldout_assistant_nll": s["final_heldout_assistant_nll"],
             "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        (d / "receipt.json").write_text(json.dumps(r, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return r
    if row["kind"] == "train":
        d = run_dir(jid)
        final = d / "final.pt"
        if not final.is_file():
            raise RuntimeError("Training exited but final.pt missing")
        last = [json.loads(x) for x in (d / "progress.jsonl").read_text().splitlines() if x.strip()]
        vals = [x for x in last if "val_nll_general" in x]
        meta = json.loads((d / "run_meta.json").read_text())
        n_steps = steps_of(jid)
        if not last or last[-1]["step"] != n_steps or last[-1]["tokens_seen"] != n_steps * 131072:
            raise RuntimeError(f"Final progress record is not the complete {n_steps * 131072 / 1e9:.1f}B-token schedule")
        r = {"checkpoint_sha256": sha(final), "path": str(final), "steps": n_steps,
             "tokens_seen": last[-1]["tokens_seen"], "params_total": meta["params_total"],
             "final_val": {k: v for k, v in vals[-1].items() if k.startswith("val_nll")},
             "locked_eval_exclusion": meta.get("locked_eval_exclusion"),
             "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        (d / "receipt.json").write_text(json.dumps(r, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return r
    if jid in BPB_EVAL:
        # bpb_rescore_v1.py writes one result file and no receipt.json; verify it is complete and for this checkpoint.
        p = eval_dir(jid) / "bpb_rescore_v1.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        ck = eval_ckpt(jid)
        if (r.get("schema") != "t64-tokenizer-cmp-bpb-v1" or r["checkpoint_sha256"] != sha(ck)
                or r["tokenizer_sha256"] != sha(Path(BPB_EVAL[jid]["tokenizer"]))
                or "bits_per_byte" not in r["results"].get("g1_val", {})):
            raise RuntimeError("BPB result missing, partial or for another checkpoint/tokenizer")
        return {"result_sha256": sha(p), "eval_root": str(eval_dir(jid)), "checkpoint_sha256": r["checkpoint_sha256"],
                "tokenizer_sha256": r["tokenizer_sha256"], "g1_val_bits_per_byte": r["results"]["g1_val"]["bits_per_byte"]}
    if jid in FACTUAL_EVAL:
        p = eval_dir(jid) / "factual_likelihood_v1.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        ck = eval_ckpt(jid)
        if r.get("schema") != "t64-factual-likelihood-v1" or r["checkpoint_sha256"] != sha(ck) or r["mc"]["chat"]["all"]["n"] < 500:
            raise RuntimeError("Factual-likelihood result missing, partial or for another checkpoint")
        return {"result_sha256": sha(p), "eval_root": str(eval_dir(jid)), "checkpoint_sha256": r["checkpoint_sha256"],
                "chance": r["mc"]["chat"]["all"]["chance"],
                **{f"{st}_{k}": r["mc"][st]["all"][k] for st in ("chat", "plain") for k in ("acc_norm", "mean_margin")}}
    if jid in VARIANT_EVAL and VARIANT_EVAL[jid]["decoding"] == "ifeval_lite":
        p = eval_dir(jid) / "receipt.json"
        r = json.loads(p.read_text(encoding="utf-8"))
        ext = VARIANT_EVAL[jid].get("fixture") == "ext"
        if (r.get("schema") != "t64-ifeval-lite-v1" or r.get("n_prompts") != (IFEVAL_EXT_PROMPTS if ext else 120)
                or r["checkpoint_sha256"] != sha(eval_ckpt(jid))
                or ext and r.get("fixture_sha256") != sha(IFEVAL_EXT_FIXTURE)):
            raise RuntimeError("IFEval-lite result missing, partial or for another checkpoint")
        return {"eval_receipt_sha256": sha(p), "eval_root": str(eval_dir(jid)), "checkpoint_sha256": r["checkpoint_sha256"], "prompt_strict": r["result"]["prompt_strict"], "instruction_strict": r["result"]["instruction_strict"]}
    p = eval_dir(jid) / "receipt.json"
    de = DEPTH_EVAL.get(jid)
    r = json.loads(p.read_text(encoding="utf-8"))
    if r.get("locked_full_48x128_complete") is not True or r.get("n_prompts") != 48 or r.get("max_new_tokens") != 128:
        raise RuntimeError("Missing complete locked 48x128 output")
    return {"eval_receipt_sha256": sha(p), "eval_root": str(eval_dir(jid)),
            "checkpoint_sha256": sha(run_dir(_eval_of(jid) or jid) / "final.pt"),
            **({"depth_override": json.loads((eval_dir(jid) / "depth_override.json").read_text(encoding="utf-8"))} if de else {})}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def pause_status(at=None):
    """Return "paused: <owner> until <until>" while Q/pause.json exists and its `until` (ISO time; naive = UTC) is in the future, else None.
    A malformed pause file fails OPEN (no pause) so the queue can never be wedged by a bad sidecar."""
    if not PAUSE.is_file():
        return None
    try:
        d = json.loads(PAUSE.read_text(encoding="utf-8"))
        until = dt.datetime.fromisoformat(str(d["until"]).replace("Z", "+00:00"))
        if until.tzinfo is None:
            until = until.replace(tzinfo=dt.timezone.utc)
        if until > (at or dt.datetime.now(dt.timezone.utc)):
            return f"paused: {d.get('owner', 'unknown')} until {d['until']}"
    except (ValueError, KeyError, TypeError, OSError):
        return None
    return None


def set_pause(owner: str, until_iso: str, reason: str = "") -> dict:
    """Atomically write only pause.json (never state.json / lock); safe while a job runs."""
    dt.datetime.fromisoformat(until_iso.replace("Z", "+00:00"))  # validate
    rec = {"owner": owner, "until": until_iso, "reason": reason, "set_utc": now()}
    atomic_write(PAUSE, rec)
    return rec


def clear_pause() -> dict:
    if PAUSE.is_file():
        PAUSE.unlink()
    return {"cleared": True}


_JOB_FINISHED = [False]   # set by tick() when it ran a job to success; lets --tick chain the next job without waiting for the next 5-min trigger
LANE_REFRESH_S = 60.0     # chain loop re-reads lanes.json this often
MAX_CHAINED_JOBS = 500     # per --tick process (24 stranded lane 1 for 5 h on 10-19 while lane 0 ran a 10 h job); T64_QUEUE_SINGLE_TICK=1 restores one-job-per-trigger


def default_runner(job: dict, argv: list, env: dict, log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as log:
        res = subprocess.run(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    return res.returncode


def build_child_env(row: dict, base_env: dict = None, run_fn=None) -> dict:
    """Build the legacy queue child environment, optionally adding process-local MSVC variables."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(row.get("lane", QUEUE_GPU))
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(REPO)
    tr = EXTRA_TRAIN.get(row.get("run"), {}) if row.get("kind") == "train" else {}
    if tr.get("vc_env", False):
        run = run_fn or subprocess.run
        # One raw command string: the argv-list form is quoted with backslash-escaped quotes, which cmd /c rejects (WRX80 rc 1).
        result = run(f'cmd /c "call "{VCVARS64}" >nul && set"',
                     capture_output=True, text=True, check=True)
        for line in result.stdout.splitlines():
            if not line:
                continue
            separator = line.find("=", 1 if line.startswith("=") else 0)
            if separator < 0:
                continue
            key, value = line[:separator], line[separator + 1:]
            # Windows environment names are case-insensitive; replace inherited spellings.
            for existing in list(env):
                if existing.casefold() == key.casefold():
                    del env[existing]
            env[key] = value
    return env


def row_python_error(row: dict) -> str | None:
    """Return a row-local interpreter preflight error without blocking unrelated queue jobs."""
    if row.get("kind") != "train":
        return None
    tr = EXTRA_TRAIN.get(row.get("run"), {})
    if "python" not in tr:
        return None
    path = Path(tr["python"])
    if not path.exists():
        return f"Missing row interpreter {path}"
    return None


def execute_job(job: dict, lane: str, state: dict, path: Path, state_lock, runner_fn=None) -> int:
    fresh = job["attempts"] == 0
    if fresh and job["kind"] == "train" and run_dir(job["run"]).exists():
        raise RuntimeError("Refusing to overwrite existing run dir " + str(run_dir(job["run"])))

    with state_lock:
        job["state"] = "running"
        job["lane"] = str(lane)
        job["attempts"] += 1
        job.setdefault("started_utc", now())
        job["last_start_utc"] = now()
        atomic_write(path, state)

    argv = command(job)
    child_env = build_child_env({**job, "lane": lane})

    (Q / "logs").mkdir(exist_ok=True)
    log_path = Q / "logs" / f"{job['id']}.log"

    runner = runner_fn or default_runner
    rc = runner(job, argv, child_env, log_path)

    with state_lock:
        job["exit_code"] = rc
        job["completed_utc"] = now()
        try:
            if rc != 0:
                raise RuntimeError(f"Child exit code {rc}")
            if runner_fn is not None:
                try:
                    job["receipt"] = receipt(job)
                except Exception:
                    job["receipt"] = {"fake": True, "completed_utc": now()}
            else:
                job["receipt"] = receipt(job)
            job["state"] = "succeeded"
            print("SUCCEEDED", job["id"], f"(lane {lane})", json.dumps(job["receipt"]))
        except Exception as exc:
            job["failure"] = repr(exc)
            job["state"] = "failed"
            if job["kind"] == "train" and rc != 0 and job["attempts"] < MAX_ATTEMPTS and (run_dir(job["run"]) / "latest.pt").is_file():
                job["state"] = "running"
            print("FAILED/RETRY" if job["state"] == "running" else "FAILED", job["id"], f"(lane {lane})", repr(exc))
        atomic_write(path, state)

    return rc


def tick(dry_run: bool = False, runner_fn=None, admission_fn=None, single_step: bool = True) -> int:
    path = Q / "state.json"
    if not path.is_file():
        raise RuntimeError("Queue not initialized; use --initialize")
    with lock():
        state = inspect_state(path)
        if merge_appended(state):
            atomic_write(path, state)
            state = inspect_state(path)
        if apply_skips(state):
            atomic_write(path, state)
        paused = pause_status()
        if paused:  # owner pause: admit nothing new (fresh or resume); any running worker already holds its own process
            print(json.dumps({"admitted": False, "paused": paused}))
            return 0

        lanes = read_lanes()
        by_id = {r["id"]: r for r in state["jobs"]}
        resume = [r for r in state["jobs"] if r["state"] == "running"]

        lane_counts = {}
        for r in resume:
            l = str(r.get("lane", QUEUE_GPU))
            lane_counts[l] = lane_counts.get(l, 0) + 1
        if any(c > 1 for c in lane_counts.values()) or len(resume) > len(lanes):
            print("HALTED: multiple running jobs on a lane")
            return 3

        busy_lanes = set(lane_counts.keys())
        free_lanes = [l for l in lanes if l not in busy_lanes]

        jobs_to_run = []  # list of (job, lane, is_resume)
        for r in resume:
            l = str(r.get("lane", QUEUE_GPU))
            jobs_to_run.append((r, l, True))

        assigned_ids = {j["id"] for j, _, _ in jobs_to_run}
        for l in free_lanes:
            cand = pick_next_for_lane(state, path, lane=l, assigned_ids=assigned_ids)
            if cand is not None:
                jobs_to_run.append((cand, l, False))
                assigned_ids.add(cand["id"])

        if not jobs_to_run:
            print("NO ELIGIBLE JOB")
            return 0

        adm_fn = admission_fn or (lambda lane: admission(lane=lane))
        admitted = []
        for job, l, is_resume in jobs_to_run:
            row_error = row_python_error(job)
            if row_error:
                job["state"] = "failed"
                job["failure"] = repr(RuntimeError(row_error))
                atomic_write(path, state)
                print(f"FAILED {job['id']} (lane {l}) {row_error}")
                continue
            try:
                resources, blockers = adm_fn(l)
            except Exception as exc:
                print(f"ADMISSION UNAVAILABLE (lane {l}): {exc}")
                continue
            if blockers:
                print(json.dumps({"admitted": False, "job": job["id"], "lane": l,
                                  "blockers": blockers, "resources": resources}))
                continue
            if job["attempts"] >= MAX_ATTEMPTS:
                job["state"] = "failed"
                job["failure"] = "attempt limit"
                atomic_write(path, state)
                continue
            job["admission_resources"] = resources
            admitted.append((job, l, is_resume))

        if not admitted:
            return 2 if any(r for r in [r for _, _, _ in jobs_to_run]) else 0

        for job, l, is_resume in admitted:
            argv = command(job)
            fresh = job["attempts"] == 0
            if fresh and job["kind"] == "train" and run_dir(job["run"]).exists():
                raise RuntimeError("Refusing to overwrite existing run dir " + str(run_dir(job["run"])))
            print(json.dumps({"candidate": job["id"], "lane": l, "admitted": True, "resume": not fresh,
                              "command": argv, "resources": job.get("admission_resources")}), flush=True)

        if dry_run:
            return 0

        state_lock = threading.Lock()

        if len(admitted) == 1 and single_step:
            job, l, _ = admitted[0]
            rc = execute_job(job, l, state, path, state_lock, runner_fn=runner_fn)
            if job["state"] == "succeeded":
                _JOB_FINISHED[0] = True
            return 0 if job["state"] == "succeeded" else 4

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(len(lanes), len(admitted))) as executor:
            active_futures = {}  # future -> (job, lane)
            chained_count = len(admitted)

            for job, l, _ in admitted:
                fut = executor.submit(execute_job, job, l, state, path, state_lock, runner_fn=runner_fn)
                active_futures[fut] = (job, l)

            while active_futures:
                done, _ = concurrent.futures.wait(active_futures.keys(), timeout=LANE_REFRESH_S,
                                                  return_when=concurrent.futures.FIRST_COMPLETED)
                # Jobs appended (--append-jobs sidecar) after this chain started: merge into the in-memory state the
                # chain owns, so an idle lane can admit them. Merging admits nothing, so it also runs while paused.
                if not single_step and not os.environ.get("T64_QUEUE_SINGLE_TICK"):
                    with state_lock:
                        before = set(state.get("appended", {}))
                        try:
                            merged = merge_appended(state)
                        except Exception as exc:
                            merged = False
                            print(json.dumps({"merge_appended_error": repr(exc), "via": "chain_refresh"}), flush=True)
                        if merged:
                            register_appended(state)
                            apply_skips(state)
                            atomic_write(path, state)
                            print(json.dumps({"merged_appended": sorted(set(state["appended"]) - before),
                                              "via": "chain_refresh"}), flush=True)
                # Lanes added with --set-lanes while this chain runs: admit onto them too (the chain owns the lock).
                if not single_step and not os.environ.get("T64_QUEUE_SINGLE_TICK") and chained_count < MAX_CHAINED_JOBS \
                        and not pause_status():
                    active_lanes = {ln for _, ln in active_futures.values()}
                    for new_lane in [ln for ln in read_lanes() if ln not in active_lanes]:
                        current_assigned = {j["id"] for j, _ in active_futures.values()}
                        cand = pick_next_for_lane(state, path, lane=new_lane, assigned_ids=current_assigned)
                        if cand is None:
                            continue
                        try:
                            res, blk = adm_fn(new_lane)
                        except Exception:
                            continue
                        if blk or cand["attempts"] >= MAX_ATTEMPTS:
                            continue
                        if cand["attempts"] == 0 and cand["kind"] == "train" and run_dir(cand["run"]).exists():
                            continue
                        cand["admission_resources"] = res
                        print(json.dumps({"candidate": cand["id"], "lane": new_lane, "admitted": True,
                                          "resume": cand["attempts"] != 0, "command": command(cand),
                                          "resources": res, "via": "lane_refresh"}), flush=True)
                        active_futures[executor.submit(execute_job, cand, new_lane, state, path, state_lock,
                                                       runner_fn=runner_fn)] = (cand, new_lane)
                        chained_count += 1
                for fut in done:
                    fin_job, fin_lane = active_futures.pop(fut)
                    if fin_job["state"] == "succeeded":
                        _JOB_FINISHED[0] = True

                    if not single_step and not os.environ.get("T64_QUEUE_SINGLE_TICK") and chained_count < MAX_CHAINED_JOBS:
                        if not pause_status():
                            current_assigned = {j["id"] for j, _ in active_futures.values()}
                            next_cand = pick_next_for_lane(state, path, lane=fin_lane, assigned_ids=current_assigned)
                            if next_cand is not None:
                                try:
                                    res, blk = adm_fn(fin_lane)
                                    if not blk and next_cand["attempts"] < MAX_ATTEMPTS:
                                        next_cand["admission_resources"] = res
                                        argv = command(next_cand)
                                        fresh = next_cand["attempts"] == 0
                                        print(json.dumps({"candidate": next_cand["id"], "lane": fin_lane,
                                                          "admitted": True, "resume": not fresh,
                                                          "command": argv, "resources": res}), flush=True)
                                        new_fut = executor.submit(execute_job, next_cand, fin_lane, state, path, state_lock, runner_fn=runner_fn)
                                        active_futures[new_fut] = (next_cand, fin_lane)
                                        chained_count += 1
                                except Exception:
                                    pass

        all_succeeded = all(j["state"] == "succeeded" for j, _, _ in admitted)
        return 0 if all_succeeded else 4


def plan_readonly() -> dict:
    """Plan from a snapshot, with all sidecars applied only to local memory.

    No lock opens, state/sidecar writes, admission probes or job launches. Use
    --tick only under the existing live lease and worker serialization.
    """
    path = Q / "state.json"
    state = inspect_state(path)
    merged = merge_appended(state)
    skipped = apply_skips(state)
    lanes = read_lanes()
    paused = pause_status()
    by_id = {row["id"]: row for row in state["jobs"]}
    running = [row for row in state["jobs"] if row["state"] == "running"]
    counts = {}
    for row in running:
        lane = str(row.get("lane", QUEUE_GPU))
        counts[lane] = counts.get(lane, 0) + 1
    unsafe_lane_state = (
        any(n > 1 for n in counts.values())
        or len(running) > len(lanes)
        or any(lane not in lanes for lane in counts)
    )
    assigned = {row["id"] for row in running}
    planned = [{
        "id": row["id"], "kind": row["kind"], "lane": str(row.get("lane", QUEUE_GPU)),
        "resume": True, "interpreter_error": row_python_error(row),
    } for row in running]
    if not paused and not unsafe_lane_state:
        for lane in lanes:
            if lane in counts:
                continue
            candidate = pick_next_for_lane(
                state, path, lane=lane, assigned_ids=assigned, persist_state=False
            )
            if candidate is not None:
                planned.append({
                    "id": candidate["id"], "kind": candidate["kind"], "lane": lane,
                    "resume": False, "interpreter_error": row_python_error(candidate),
                })
                assigned.add(candidate["id"])
    return {
        "mode": "plan-readonly", "queue": "english_facts_long_v2",
        "queue_state_sha256": sha(path),
        "lanes": lanes,
        "paused": paused,
        "lane_conflict": unsafe_lane_state,
        "sidecars_merged_in_memory": merged,
        "skips_applied_in_memory": skipped,
        "plan": [] if paused or unsafe_lane_state else planned,
        "queue_state_touched": False,
        "worker_lock_acquired": False,
        "gpu_admission_run": False,
        "training_launched": False,
        "warning": "Eligibility projection only; no GPU/lease or checkpoint verification",
    }


def tick_chain(runner_fn=None, admission_fn=None) -> int:
    """Run tick() with continuous lane chaining while jobs succeed;
    stops on 'no eligible job', pause, blocked admission or any failure. Removes the idle GPU gap between jobs."""
    return tick(dry_run=False, runner_fn=runner_fn, admission_fn=admission_fn, single_step=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("initialize", "status", "tick", "dry-run", "source-preflight", "plan-readonly"):
        g.add_argument("--" + f, action="store_true")
    g.add_argument("--set-lanes", metavar="JSON",
                   help="JSON list of lane IDs (or file) written to lanes.json; safe while a job runs")
    g.add_argument("--append-jobs", type=Path, metavar="JSON",
                   help="append new queued jobs (list of {id, arch, [qat_bits], [blocked], [description]}); "
                        "writes only appended_jobs.json atomically, safe while a job runs")
    ap.add_argument("--with-factual-eval", action="store_true",
                    help="with --append-jobs: also append a '<id>_factual' factual_eval row after every train/SFT entry")
    g.add_argument("--set-priority", metavar="JSON",
                   help="ordered JSON list of job ids (or file) written to priority.json; read at tick time")
    g.add_argument("--skip", metavar="JSON",
                   help="JSON list of job ids (or file) written to skip.json; at tick time still-queued ones become skipped")
    g.add_argument("--set-pause", nargs=2, metavar=("OWNER", "UNTIL_ISO"),
                   help="write pause.json: tick admits no new job until the ISO time (e.g. 2026-10-16T20:00:00-07:00)")
    g.add_argument("--clear-pause", action="store_true")
    ap.add_argument("--pause-reason", default="")
    a = ap.parse_args()
    _source_proof = (verify_bound_source(_QUEUE_RELEASE_BINDING, full=True)
                     if _QUEUE_RELEASE_BINDING is not None else None)
    if a.source_preflight:
        if _source_proof is None:
            raise RuntimeError("--source-preflight requires explicit pinned source environment")
        print(json.dumps({"mode": "source-preflight", "queue": "english_facts_long_v2",
                          **_source_proof,
                          "v1_module": str(Path(v1.__file__).absolute()),
                          "training_entrypoint": str(REPO / "experiments/t64_quality/train_t64cs.py"),
                          "queue_state_touched": False, "gpu_admission_run": False}, sort_keys=True))
        return
    if a.plan_readonly:
        if _source_proof is None:
            raise RuntimeError("--plan-readonly requires explicit pinned source environment")
        print(json.dumps({**_source_proof, **plan_readonly()}, sort_keys=True))
        return
    if a.dry_run and _QUEUE_RELEASE_BINDING is not None:
        raise RuntimeError("Pinned-source --dry-run may modify queue state; use --plan-readonly")
    if a.set_lanes:
        print(json.dumps(set_lanes(a.set_lanes))); return
    if a.set_pause:
        print(json.dumps(set_pause(a.set_pause[0], a.set_pause[1], a.pause_reason))); return
    if a.clear_pause:
        print(json.dumps(clear_pause())); return
    if a.skip:
        print(json.dumps(set_skip(a.skip))); return
    if a.set_priority:
        print(json.dumps(set_priority(a.set_priority))); return
    if a.append_jobs:
        print(json.dumps(append_jobs(a.append_jobs, a.with_factual_eval))); return
    if sys.platform != "win32":
        raise RuntimeError("Native WRX80 Windows required")
    if a.initialize:
        Q.mkdir(parents=True, exist_ok=True); (Q / "logs").mkdir(exist_ok=True)
        if (Q / "state.json").exists():
            raise FileExistsError("Queue already registered: use --status")
        atomic_write(Q / "state.json", initial_state())
        print(json.dumps({"initialized": True, "jobs": len(initial_state()["jobs"])})); return
    if a.status:
        s = inspect_state(Q / "state.json")
        merge_appended(s)  # in-memory view only; the next tick persists it
        register_appended(s)  # so sidecar-only sft/eval_variant rows rank correctly in the view
        apply_skips(s)  # in-memory view only; the next tick persists it
        prio = read_priority()
        lanes = read_lanes()
        summary = []
        for j in s["jobs"]:
            row = {"id": j["id"], "state": j["state"], "attempts": j["attempts"]}
            if j["state"] == "running":
                row["lane"] = str(j.get("lane", QUEUE_GPU))
            summary.append(row)
        print(json.dumps(summary, indent=1))
        print("lanes:", json.dumps(lanes))
        print("running lanes:", json.dumps({j["id"]: str(j.get("lane", QUEUE_GPU)) for j in s["jobs"] if j["state"] == "running"}))
        print("priority:", json.dumps(prio))
        print("pause:", pause_status() or "none")
        sk = set(read_skip())
        print("skipped:", json.dumps([j["id"] for j in s["jobs"] if j["state"] == "skipped"]),
              "| pending skip.json ids:", json.dumps(sorted(sk - {j["id"] for j in s["jobs"] if j["state"] == "skipped"})))
        print("effective order (queued/running):", json.dumps(
            [j["id"] for j in effective_order(s, prio) if j["state"] in ("queued", "running")])); return
    raise SystemExit(tick(dry_run=True) if a.dry_run else tick_chain())


if __name__ == "__main__":
    main()
