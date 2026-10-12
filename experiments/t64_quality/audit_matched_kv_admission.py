#!/usr/bin/env python3
"""Read-only, fail-closed static admission audit for the existing A1/A2 queue.

This script NEVER launches training or treats corpus-level license labels as approval.
Writes exactly one create-only JSON report when --output is supplied.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
LOCKS = (
    ("persona/ultra/eval/ultra_female_style_eval_120_v1.jsonl",
     "persona/ultra/eval/ultra_female_style_eval_120_v1.lock.json", 120),
    ("persona/ultra/eval/ultra_embodied_n64_eval_40_v1.jsonl",
     "persona/ultra/eval/ultra_embodied_n64_eval_40_v1.lock.json", 40),
)


def sha256(p: Path) -> str:
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def argv_value(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def audit(queue: Path, probe_runtime: bool = True) -> dict:
    q = json.loads(queue.read_text(encoding="utf8"))
    errors = []
    pins = {}
    def check(condition, message):
        if not condition:
            errors.append(message)

    check(q.get("schema") == "t64-kvmatched-queue-v1", "unexpected queue schema")
    jobs = q["jobs"]
    check(len(jobs) == 2, "must have two matched arms")
    j1, j2 = jobs
    check([j["name"] for j in jobs] == ["A1_unsharedKV", "A2_sharedKV"], "unexpected arm labels")
    for i, job in enumerate(jobs):
        cfg = job["arch"]
        check(cfg.get("kv_share_loops") is (i == 1), "KV condition mismatch")
        check(cfg.get("use_moe") is False and cfg.get("use_engram") is False, "MoE/Engram contamination")
        check(cfg.get("n_physical_layers") == 4 and cfg.get("loops") == 3, "wrong depth")
        check(cfg.get("n_kv_heads") == 2 and cfg.get("d_model") == 512 and
              cfg.get("shared_ffn_hidden") == 1408, "wrong model dimensions")
        check(job["steps"] == 10000 and job["effective_training_tokens"] == 81920000,
              "token accounting mismatch")
        check(job["status"] == "PREPARED_NOT_LAUNCHED", "queue incorrectly claims launch")
        target = Path(job["target_dir"])
        check(not target.exists() and not target.is_symlink(), f"run path already occupied: {target}")
        check("--no-resume" in job["trainer_argv"], "resume mode is forbidden")
        check(json.loads(argv_value(job["trainer_argv"], "--arch")) == cfg, "argv architecture mismatch")
        check(argv_value(job["trainer_argv"], "--save-dir") == str(target), "argv save path mismatch")
        check(argv_value(job["trainer_argv"], "--steps") == "10000", "argv steps mismatch")
        check(argv_value(job["trainer_argv"], "--batch-size") == "32", "argv batch mismatch")
        check(argv_value(job["trainer_argv"], "--seq-len") == "256", "argv sequence mismatch")
        check(argv_value(job["trainer_argv"], "--grad-accum") == "1", "argv grad accumulation mismatch")
        check(argv_value(job["trainer_argv"], "--qat-start-frac") == "0.75", "QAT mismatch")
    check({k: v for k, v in j1["arch"].items() if k != "kv_share_loops"} ==
          {k: v for k, v in j2["arch"].items() if k != "kv_share_loops"},
          "additional architecture differences")
    def normalized_args(j):
        a = j["trainer_argv"].copy()
        for flag in ("--save-dir", "--arch"):
            i = a.index(flag)
            del a[i:i + 2]
        return a
    check(normalized_args(j1) == normalized_args(j2), "non-architecture command arguments differ")
    check(q.get("new_ultra_persona_sft_admission") is False, "SFT admitted in queue")
    check(q.get("holdout_training_admission") is False, "held-out data admitted in queue")

    root = Path(j1["target_dir"]).parent
    baseline = root / q["reference_baseline"]
    data = Path(argv_value(j1["trainer_argv"], "--data-dir"))
    items = {
        "run_meta.json": (baseline / "run_meta.json", q["reference_run_meta_sha256"]),
        "final.pt": (baseline / "final.pt", q["reference_checkpoint_sha256"]),
        "train_persona.bin": (baseline / "train_persona.bin", q["reference_persona_bin"]["sha256"]),
    }
    for name, metadata in q["source_data_pins"].items():
        items["data/" + name] = (data / name, metadata["sha256"])
    for name, (file, expected) in items.items():
        if not file.is_file() or file.is_symlink():
            errors.append(f"missing or symlink pinned input: {name}")
            continue
        actual = sha256(file)
        pins[name] = {"sha256": actual, "match": actual == expected, "bytes": file.stat().st_size}
        check(actual == expected, "input SHA-256 drift: " + name)
    for data_path, lock_path, expected_rows in LOCKS:
        source, lock = REPO / data_path, REPO / lock_path
        record = json.loads(lock.read_text())
        digest = sha256(source)
        check(digest == record["sha256"], "held-out evaluation checksum drift: " + data_path)
        check(sum(bool(s.strip()) for s in source.read_text().splitlines()) == expected_rows,
              "held-out evaluation row count drift: " + data_path)
        check(record.get("training_admission") in (False, "FORBIDDEN"),
              "evaluation lock unexpectedly authorizes training")
        pins[data_path] = {"sha256": digest, "match": digest == record["sha256"],
                           "rows": expected_rows, "trainable": False}
    tokenizer = json.loads((data / "tokenizer/tokenizer.json").read_text())
    vocab = len(tokenizer["model"]["vocab"])
    check(vocab == 8192, f"vocabulary is {vocab}, not 8192")
    versions = {}
    for package in ("torch", "transformers", "tokenizers", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    runtime = {"tested": probe_runtime, "working": None}
    if probe_runtime:
        snippet = "from experiments.t64_quality.eval_persona_quality import load_tokenizer; t=load_tokenizer(" + repr(str(data / "tokenizer")) + "); assert len(t)==8192"
        r = subprocess.run([sys.executable, "-c", snippet], cwd=REPO,
                           capture_output=True, text=True, timeout=25)
        runtime = {"tested": True, "working": r.returncode == 0, "exit_code": r.returncode,
                   "error_tail": r.stderr[-950:] if r.returncode else ""}
    blockers = [
        "Source-level copyright/rights, attribution, PII, and revision provenance lack independent approval.",
        "Host resource admission must be checked immediately before scheduling; local inference has priority.",
        "Human approval of SFT remains zero; frozen 120/40 eval sets must never enter training.",
    ]
    if runtime.get("working") is False:
        blockers.append("Configured Python tokenizer loading fails; fix or select a validated isolated environment.")
    if errors:
        blockers.append("Pinned static inputs or matched-run requirements failed verification.")
    return {
        "schema": "t64-kvmatched-admission-audit-v1",
        "queue_sha256": sha256(queue), "static_checks_pass": not errors,
        "errors": errors, "pins": pins, "tokenizer_vocab": vocab,
        "versions": versions, "runtime_tokenizer": runtime,
        "launch_authorized": False, "training_started": False,
        "blockers": blockers,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--skip-runtime-probe", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing overwrite of existing audit: " + str(args.output))
    report = audit(args.queue, probe_runtime=not args.skip_runtime_probe)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print("STATIC_PASS" if report["static_checks_pass"] else "STATIC_FAIL",
          "LAUNCH_BLOCKED", "blockers", len(report["blockers"]))
    if report["errors"]:
        print(*report["errors"], sep="\n", file=sys.stderr)
    raise SystemExit(0 if report["static_checks_pass"] else 1)


if __name__ == "__main__":
    main()
