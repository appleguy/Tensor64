#!/usr/bin/env python3
"""Pinned, persona-free, create-only matched English/facts CUDA training.

Launch gate: native Windows, GPU/memory/disk admission, verified original 8k
tokenizer and both source-data receipt hashes. One run per arm/stage, never a
resume of legacy G11 or any competing inference/trainer. Non-canary stages
require a separate independently reviewed quality promotion.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RECIPE = REPO / "experiments/t64_quality/matched_english_facts_cuda_v3.json"
MODEL_MODULE_HASH = "bc0aaaab9cdf76e6a5418ef66217eab8949d8b07b14c1499c8265ca5ce226065"
BASE_MODEL_HASH = "078c127e968dcd83e7c3501dc7cae355ea723b6ed69942d887d8ef45d9ea2679"
SAMPLER_HASH = "d632a70e79be0a5eab3b0a05ff797e535253b2e18af47b853325432dbeb8152c"


def sha(path: Path, *, source_code: bool = False) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if source_code:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for b in iter(lambda: f.read(4 << 20), b""):
                h.update(b)
    return h.hexdigest()


def load_recipe(path: Path = RECIPE) -> dict:
    r = json.loads(path.read_text(encoding="utf-8"))
    if r["schema"] != "t64-english-facts-matched-wrx-cuda-recipe-v3":
        raise ValueError("Invalid pinned matched recipe")
    p = r["experiment"]
    if (p["batch_size"] * p["seq_len"] * p["grad_accum"] != p["effective_tokens_per_step"]
        or p["effective_tokens_per_step"] != 8192 or p["seed"] != 1996
        or p["mixture"] != {"general": 0.92, "reasoning": 0.08}
        or r["model"]["use_moe"] is not False or r["model"]["use_engram"] is not False
        or r["model"]["vocab_size"] != 8192):
        raise ValueError("Unexpected model/data/compute variation in matched recipe")
    if set(r["arms"]) != {"conservative", "refined"}:
        raise ValueError("Expected two code-scrubbed matched data arms")
    if not r["constraints"].get("mandatory_48prompt_compiled_eval_doc_exclusions"):
        raise ValueError("Refusing unfiltered compiled pretraining corpus")
    if not r["constraints"].get("no_unfiltered_v2_sampler_fallback"):
        raise ValueError("Refusing possible unfiltered document sampler fallback")
    for arm in r["arms"].values():
        if len(arm.get("locked_eval_audit_sha256", "")) != 64 or not arm.get("locked_eval_audit_filename"):
            raise ValueError("Matched arm lacks SHA-pinned 48-question compiled audit")
    return r


def source_code_receipts() -> dict[str, str]:
    paths = {
        "t64cs_hybrid.py": (REPO / "experiments/t64_quality/t64cs_hybrid.py", MODEL_MODULE_HASH),
        "model.py": (REPO / "experiments/t64_quality/model.py", BASE_MODEL_HASH),
        "document_masked_sampler_v2.py": (REPO / "experiments/t64_quality/document_masked_sampler_v2.py", SAMPLER_HASH),
        "locked_eval_exclusion_sampler_v1.py": (REPO / "experiments/t64_quality/locked_eval_exclusion_sampler_v1.py", "faebbb79720d0d8d88cb0ac7697689d0ecb8a98ac5fffc3d045edc0d95fcd404"),
    }
    result = {}
    for name, (path, expected) in paths.items():
        digest = sha(path, source_code=True)
        if digest != expected:
            raise RuntimeError(f"Runtime code changed: {name} {digest} != {expected}")
        result[name] = digest
    return result


def lr_schedule(step: int, steps: int, warmup: int, peak: float, min_frac: float) -> float:
    if not (1 <= warmup < steps and 0 < min_frac < 1):
        raise ValueError("Invalid bounded cosine schedule")
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(1, steps - warmup)
    return peak * (min_frac + (1 - min_frac) * (1 + math.cos(math.pi * frac)) / 2)


def stage_spec(recipe: dict, stage: str) -> dict:
    if stage not in recipe["stages"]:
        raise ValueError("Unknown training stage")
    s = recipe["stages"][stage]
    if s["warmup"] >= s["steps"] or s["steps"] <= 0:
        raise ValueError("Stage has unusable LR warmup")
    return s


def contract(recipe: dict, arm: str, stage: str, recipe_path: Path,
             tokenizer_json: Path) -> dict:
    return {
        "schema": "t64-frozen-english-facts-run-contract-v1",
        "run_name": stage + "_" + arm + "_seed" + str(recipe["experiment"]["seed"]),
        "arm": arm, "stage": stage,
        "architecture": recipe["model"], "experiment": recipe["experiment"],
        "stage_spec": stage_spec(recipe, stage),
        "source_manifest_sha256": recipe["arms"][arm]["manifest_sha256"],
        "locked_eval_audit_sha256": recipe["arms"][arm]["locked_eval_audit_sha256"],
        "source_dir": recipe["arms"][arm]["data_dir"],
        "recipe_sha256": sha(recipe_path),
        "tokenizer_sha256": sha(tokenizer_json),
        "runtime_code_sha256": source_code_receipts(),
        "runner_sha256": sha(Path(__file__), source_code=True),
    }


def frozen_eos_token_id(tokenizer_json: Path) -> int:
    # Training consumes pretokenized uint16 streams. A full Transformers
    # installation is NOT required; inspect the immutable original tokenizer
    # JSON directly, preventing accidental unknown special token identity.
    from experiments.t64_quality.preflight_english_facts_cuda_v1 import TOKENIZER_SHA
    if sha(tokenizer_json) != TOKENIZER_SHA:
        raise RuntimeError("Original tokenizer SHA mismatch")
    raw = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    specials = {entry["content"]: entry["id"] for entry in raw["added_tokens"]}
    if (len(vocab) != 8192 or specials.get("<|endoftext|>") != 0
            or specials.get("<|pad|>") != 1 or vocab.get("<|endoftext|>") != 0):
        raise RuntimeError("Frozen tokenizer special-token/vocab geometry changed")
    return 0


def contract_digest(c: dict) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_run_directory(path: Path, expected_contract: dict, resume: bool) -> bool:
    contract_file = path / "training_contract.json"
    if resume:
        if path.is_symlink() or not contract_file.is_file() or contract_file.is_symlink():
            raise FileNotFoundError("Explicit resume requires an existing pinned contract")
        if json.loads(contract_file.read_text()) != expected_contract:
            raise RuntimeError("Full optimizer/scheduler/architecture/data contract changed")
        if not (path / "latest.pt").is_file():
            raise RuntimeError("Explicit resume requires a checkpoint")
        return True
    if path.exists() or path.is_symlink():
        raise FileExistsError("Refusing to overwrite or auto-resume run directory")
    path.mkdir(parents=False, exist_ok=False)
    contract_file.write_text(json.dumps(expected_contract, indent=2, sort_keys=True) + "\n")
    return False


def atomic_checkpoint(payload: dict, path: Path, torch_module) -> None:
    temp = path.with_name(path.name + ".tmp")
    if temp.exists():
        raise FileExistsError("Stale checkpoint temporary file must be investigated")
    try:
        torch_module.save(payload, temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def run(args) -> None:
    if sys.platform != "win32" or os.name != "nt":
        raise RuntimeError("Strict native-Windows-CUDA-only policy")
    if args.stage != "canary48":
        raise RuntimeError("Long stages are blocked pending paired 48x128-token generation review and promotion")
    if not args.recipe.is_file() or args.recipe.is_symlink():
        raise RuntimeError("Missing pinned matching recipe")
    r = load_recipe(args.recipe)
    if args.arm not in r["arms"]:
        raise RuntimeError("Unknown pretraining arm")
    if not args.output_root.is_dir() or args.output_root.is_symlink():
        raise RuntimeError("Output root must already exist as a real directory")
    if not args.tokenizer_json.is_file() or args.tokenizer_json.is_symlink():
        raise RuntimeError("Missing tokenizer")
    if not args.audit_root.is_dir() or args.audit_root.is_symlink():
        raise RuntimeError("Missing pinned locked-question audit receipt directory")
    from experiments.t64_quality.preflight_english_facts_cuda_v1 import (
        TOKENIZER_SHA, ARMS, admission_reasons, competing_trainers,
        gpu_status, verify_receipt, GIB,
    )
    if (ARMS[args.arm]["manifest"] != r["arms"][args.arm]["manifest_sha256"] or
            ARMS[args.arm]["dir"] != r["arms"][args.arm]["data_dir"] or
            sha(args.tokenizer_json) != TOKENIZER_SHA):
        raise RuntimeError("Preflight source/tokenizer pins diverge")
    source = args.cache_root / r["arms"][args.arm]["data_dir"]
    receipt = verify_receipt(source, args.tokenizer_json, args.arm)
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import pinned_exclusion_groups
    audited = {}
    for name, source_meta in r["arms"].items():
        audited[name] = pinned_exclusion_groups(
            args.audit_root / source_meta["locked_eval_audit_filename"],
            source_meta["locked_eval_audit_sha256"],
            source_meta["manifest_sha256"],
        )
    def flattened(ex):
        return {(split, fam, digest)
                for split in ("train", "val")
                for fam in ("general", "reasoning")
                for digest in ex[split][fam]}
    if flattened(audited["refined"]) != flattened(audited["conservative"]):
        raise RuntimeError("Data arms have nonmatching heldout exclusions")
    if len(flattened(audited["refined"])) != 9:
        raise RuntimeError("Expected nine strictly excluded locked-question documents")
    exclusions = audited[args.arm]
    available, used = gpu_status()
    disk_e = shutil.disk_usage(args.cache_root)
    disk_out = shutil.disk_usage(args.output_root)
    busy = competing_trainers()
    blockers = admission_reasons(
        gpu_free_mib=available, e_free_bytes=disk_e.free,
        output_free_bytes=disk_out.free,
        same_volume=args.output_root.drive.upper() == args.cache_root.drive.upper(),
        active_trainers=busy,
    )
    if blockers:
        raise RuntimeError("CUDA admission rejected: " + "; ".join(blockers))
    pinned = contract(r, args.arm, args.stage, args.recipe, args.tokenizer_json)
    name = pinned["run_name"]
    dest = args.output_root / name
    if not args.resume and (dest.exists() or dest.is_symlink()):
        raise FileExistsError("Run directory already exists; create-only launch")
    if args.resume and not (dest / "training_contract.json").is_file():
        raise RuntimeError("Resume requested but pinned contract absent")

    # Heavy dependencies are loaded only AFTER resource admission.
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler
    from experiments.t64_quality.t64cs_hybrid import (
        T64CSConfig, T64CSHybrid, bf16_autocast,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("No usable native CUDA backend")
    eos_token_id = frozen_eos_token_id(args.tokenizer_json)
    exp = r["experiment"]
    stage = stage_spec(r, args.stage)
    seed = exp["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = exp["torch_tf32"]
    torch.backends.cudnn.allow_tf32 = exp["torch_tf32"]
    device = torch.device("cuda")
    model = T64CSHybrid(T64CSConfig(**r["model"])).to(device)
    n_params = sum(w.numel() for w in model.parameters())
    if n_params != 24654336:
        raise RuntimeError(f"Unexpected G11-reference geometry: {n_params} params")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=exp["lr"], betas=tuple(exp["betas"]), eps=exp["eps"],
        weight_decay=exp["weight_decay"], fused=True,
    )
    train, filtered_train_stats = build_eval_disjoint_sampler(
        source, "train", exp["seq_len"], exp["mixture"],
        eos_token_id=eos_token_id, vocab_size=8192, seed=seed, exclusions=exclusions)
    # Independently seeded validation, with the matching forbidden documents
    # removed BEFORE drawing any tokens or measuring family NLL.
    validation = {}
    filtered_val_stats = {}
    for i, fam in enumerate(exp["mixture"]):
        sampler, filt = build_eval_disjoint_sampler(
            source, "val", exp["seq_len"], {fam: 1.0},
            eos_token_id=eos_token_id, vocab_size=8192,
            seed=seed + exp["validation_seed_offset"] + i,
            exclusions=exclusions)
        validation[fam] = sampler
        filtered_val_stats[fam] = filt[fam]
    # No writable run directory exists until imports, model geometry, and
    # both train/validation document samplers are successfully initialized.
    # This prevents poisoned empty dirs on a failed runtime/shape check.
    state = prepare_run_directory(dest, pinned, args.resume)
    digest = contract_digest(pinned)
    latest = dest / "latest.pt"
    step0 = tokens_seen = supervised_seen = 0
    if state:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if ck.get("contract_sha256") != digest or ck.get("arch_config") != r["model"]:
            raise RuntimeError("Resume checkpoint mismatches pinned run geometry/source/optimizer")
        if ck["step"] >= stage["steps"] or ck["tokens_seen"] != ck["step"] * exp["effective_tokens_per_step"]:
            raise RuntimeError("Resume checkpoint has invalid token/step counters")
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        train.rng.bit_generator.state = ck["sampler_rng"]
        for name, state_dict in ck["validation_rng"].items():
            validation[name].rng.bit_generator.state = state_dict
        torch.set_rng_state(ck["torch_rng_cpu"])
        torch.cuda.set_rng_state_all(ck["torch_rng_cuda"])
        random.setstate(ck["python_rng"])
        np.random.set_state(ck["numpy_rng"])
        step0, tokens_seen = ck["step"], ck["tokens_seen"]
        supervised_seen = ck["supervised_targets_seen"]
        if not 0 <= supervised_seen <= tokens_seen:
            raise RuntimeError("Resume supervised tokens outside context budget")
        model.enable_qat(bool(ck["qat_enabled"]))
        if bool(ck["qat_enabled"]) != (step0 > math.floor(stage["steps"] * exp["qat_start_frac"])):
            raise RuntimeError("Resume checkpoint QAT state inconsistent with schedule")

    def validate() -> dict[str, float]:
        model.eval()
        losses = {}
        with torch.inference_mode():
            for family, loader in validation.items():
                total = n = 0
                for _ in range(exp["val_sequences_per_family"] // 8):
                    x, labels, left, supervised = loader.batch(8, device)
                    with bf16_autocast(device):
                        logits, _ = model(x, left_ctx=left)
                    ls = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                         labels.reshape(-1), ignore_index=-100, reduction="sum")
                    total += float(ls)
                    n += supervised
                if n <= 0:
                    raise RuntimeError("No supervised validation labels")
                losses["val_nll_" + family] = round(total / n, 6)
                losses["val_targets_" + family] = n
        model.train()
        return losses

    started = time.monotonic()
    log = dest / "progress.jsonl"
    if step0 == 0:
        init = {"event": "INIT", "contract_sha256": digest,
                "source_sha256": receipt["manifest_sha256"],
                "locked_eval_audit_sha256": r["arms"][args.arm]["locked_eval_audit_sha256"],
                "source_filter_stats": {"train": filtered_train_stats,
                                        "val": filtered_val_stats},
                "params": n_params, "step": 0, **validate()}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(init, sort_keys=True) + "\n")
        print(json.dumps(init), flush=True)

    for step in range(step0, stage["steps"]):
        model.enable_qat(step >= math.floor(stage["steps"] * exp["qat_start_frac"]))
        lr = lr_schedule(step, stage["steps"], stage["warmup"], exp["lr"], exp["min_lr_frac"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        family_targets = 0
        for _ in range(exp["grad_accum"]):
            x, labels, left, targets = train.batch(exp["batch_size"], device)
            family_targets += targets
            with bf16_autocast(device):
                logits, aux = model(x, left_ctx=left)
            nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                  labels.reshape(-1), ignore_index=-100)
            loss = (nll + exp["aux_coef"] * aux) / exp["grad_accum"]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite gradient loss")
            loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), exp["grad_clip"])
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Nonfinite gradient norm")
        optimizer.step()
        done = step + 1
        tokens_seen += exp["effective_tokens_per_step"]
        supervised_seen += family_targets
        terminal = done == stage["steps"]
        record = {"event": "TRAIN", "step": done, "tokens_seen": tokens_seen,
                  "loss_nll": round(float(nll), 6), "gradient_norm": round(float(grad_norm), 6),
                  "lr": lr, "qat_enabled": model.qat_enabled,
                  "train_supervised_targets": family_targets,
                  "supervised_targets_seen": supervised_seen,
                  "context_positions_seen": tokens_seen,
                  "elapsed_s": round(time.monotonic() - started, 2),
                  "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)}
        if done % stage["val_interval"] == 0 or terminal:
            record.update(validate())
        if done % stage["ckpt_interval"] == 0 or terminal:
            payload = {"contract_sha256": digest, "arch_config": r["model"],
                       "step": done, "tokens_seen": tokens_seen,
                       "supervised_targets_seen": supervised_seen,
                       "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                       "sampler_rng": train.rng.bit_generator.state,
                       "validation_rng": {k: v.rng.bit_generator.state for k,v in validation.items()},
                       "torch_rng_cpu": torch.get_rng_state(),
                       "torch_rng_cuda": torch.cuda.get_rng_state_all(),
                       "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                       "qat_enabled": model.qat_enabled}
            atomic_checkpoint(payload, latest, torch)
            record["latest_sha256"] = sha(latest)
            if terminal:
                final_file = dest / "final.pt"
                atomic_checkpoint({"arch": "t64cs_hybrid", "arch_config": r["model"],
                                   "model_state_dict": model.state_dict(),
                                   "qat_enabled": model.qat_enabled,
                                   "step": done, "tokens_seen": tokens_seen,
                                   "supervised_targets_seen": supervised_seen,
                                   "contract_sha256": digest}, final_file, torch)
                record["final_sha256"] = sha(final_file)
        if done % stage["log_interval"] == 0 or terminal:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            print(json.dumps(record), flush=True)
    print(json.dumps({"event": "COMPLETE", "run": name, "contract_sha256": digest,
                      "training_data": source.as_posix(),
                      "next_step": "locked 48x128-token generation + review before promotion"}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["conservative", "refined"], required=True)
    ap.add_argument("--stage", choices=["canary48", "pilot2000", "study20000", "extended80000"], default="canary48")
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--audit-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, default=RECIPE)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
