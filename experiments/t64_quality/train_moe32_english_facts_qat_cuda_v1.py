#!/usr/bin/env python3
"""Pinned, code/persona-free MoE32 E128/E256 x 25/50% QAT CUDA canaries.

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

RECIPE = REPO / "experiments/t64_quality/matched_english_facts_moe32_qat_cuda_v1.json"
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
    if r["schema"] != "t64-moe32-english-facts-matched-QAT-wrx-cuda-recipe-v1":
        raise ValueError("Invalid pinned matched recipe")
    p = r["experiment"]
    if (p["batch_size"] * p["seq_len"] * p["grad_accum"] != p["effective_tokens_per_step"]
        or p["effective_tokens_per_step"] != 8192 or p["seed"] != 1996
        or p["mixture"] != {"general": 0.92, "reasoning": 0.08}
        or r["model"]["use_moe"] is not True or r["model"]["use_engram"] is not False
        or r["model"]["vocab_size"] != 8192):
        raise ValueError("Unexpected model/data/compute variation in matched recipe")
    wanted = {f"moe32_e{e}_q{q}" for e in (128, 256) for q in (25, 50)}
    if set(r["arms"]) != wanted:
        raise ValueError("Expected four code/persona-free sparse QAT arms")
    if (r["model"]["n_groups"],r["model"]["n_physical_layers"],
        r["model"]["loops"],r["model"]["num_experts"],r["model"]["top_k"],
        r["model"]["route_mode"],r["model"]["kv_share_loops"]) != (2,2,3,32,2,"per_layer",True):
        raise ValueError("Unexpected streaming recurrence, GQA KV or sparse routing geometry")
    for arm, meta in r["arms"].items():
        exp_size = 128 if "_e128_" in arm else 256
        qat_frac = 0.5 if arm.endswith("q50") else 0.75
        if (meta["expert_ffn_hidden"] != exp_size or
            meta["qat_start_frac"] != qat_frac or
            meta["data_dir"] != "english_facts_refined_v2" or
            meta["manifest_sha256"] !=
                "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce"):
            raise ValueError("Unexpected expert/QAT/source experiment variation")
    if p["batch_size"] * p["seq_len"] * p["grad_accum"] != 8192:
        raise ValueError("Sparse candidate token budget differs")
    if (not r["constraints"].get("mandatory_48prompt_compiled_eval_doc_exclusions")
        or not r["constraints"].get("no_unfiltered_v2_sampler_fallback")
        or r["constraints"].get("expected_excluded_eval_doc_count") != 9):
        raise ValueError("MoE sparse training cannot sample raw locked-prompt documents")
    if any(v.get("locked_eval_audit_sha256") !=
         "d5e698b142c8781af00578ce1c7320f87370ba0fdb05427929c01324ed2c7063"
         for v in r["arms"].values()):
        raise ValueError("Four MoE arms require same refined exact-token audit")
    return r


def resolved_model(recipe: dict, arm: str) -> dict:
    v = dict(recipe["model"])
    v["expert_ffn_hidden"] = recipe["arms"][arm]["expert_ffn_hidden"]
    return v


def resolved_experiment(recipe: dict, arm: str) -> dict:
    v = dict(recipe["experiment"])
    v["qat_start_frac"] = recipe["arms"][arm]["qat_start_frac"]
    return v


def qat_start_step(steps: int, frac: float) -> int:
    if not (0 < frac < 1 and steps >= 8):
        raise ValueError("invalid QAT curriculum")
    return math.floor(steps * frac)


def verify_dense_promotion(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError("Dense 48x128 English/facts human-reviewed promotion receipt missing")
    j = json.loads(path.read_text())
    if (j.get("schema") != "t64-english-facts-dense-paired-canary-human-promotion-v1"
        or j.get("locked_48x128_generation_reviewed") is not True
        or j.get("source_sha_conservative") !=
            "3eba0e040a7dda108983bba79c18dd0fa8ddf84a9367d75be188c4d63001036b"
        or j.get("source_sha_refined") !=
            "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce"
        or j.get("factual_quality_promotion_approved") is not True
        or not j.get("canary_final_sha_conservative")
        or not j.get("canary_final_sha_refined")):
        raise RuntimeError("MoE canary gated behind verified dense paired human-quality promotion")
    return j


def verify_refined_locked_prompt_scan(path: Path) -> dict:
    """Require the exact audited nine forbidden documents, then remove them.

    The immutable parent binary may contain frozen prompts, but no eligible
    sample in train or heldout validation can include their whole documents.
    """
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import pinned_exclusion_groups
    groups = pinned_exclusion_groups(
        path, "d5e698b142c8781af00578ce1c7320f87370ba0fdb05427929c01324ed2c7063",
        "8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce",
    )
    family_keys = {"general", "reasoning"}
    if set(groups) != {"train", "val"} or any(set(groups[sp]) != family_keys for sp in ("train", "val")):
        raise RuntimeError("Locked evaluation exclusions missing a source family/split")
    n = sum(len(groups[sp][family]) for sp in ("train", "val") for family in family_keys)
    if (n != 9 or groups["val"]["general"] or len(groups["val"]["reasoning"]) != 1):
        raise RuntimeError("Expected nine whole banned prompt documents including one reasoning validation")
    return groups

def source_code_receipts() -> dict[str, str]:
    paths = {
        "t64cs_hybrid.py": (REPO / "experiments/t64_quality/t64cs_hybrid.py", MODEL_MODULE_HASH),
        "model.py": (REPO / "experiments/t64_quality/model.py", BASE_MODEL_HASH),
        "document_masked_sampler_v2.py": (REPO / "experiments/t64_quality/document_masked_sampler_v2.py", SAMPLER_HASH),
        "locked_eval_exclusion_sampler_v1.py": (REPO / "experiments/t64_quality/locked_eval_exclusion_sampler_v1.py",
                                                 "faebbb79720d0d8d88cb0ac7697689d0ecb8a98ac5fffc3d045edc0d95fcd404"),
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
        "architecture": resolved_model(recipe, arm),
        "experiment": resolved_experiment(recipe, arm),
        "stage_spec": stage_spec(recipe, stage),
        "source_manifest_sha256": recipe["arms"][arm]["manifest_sha256"],
        "source_dir": recipe["arms"][arm]["data_dir"],
        "recipe_sha256": sha(recipe_path),
        "tokenizer_sha256": sha(tokenizer_json),
        "runtime_code_sha256": source_code_receipts(),
        "runner_sha256": sha(Path(__file__), source_code=True),
        "moe_router_observer_sha256": sha(REPO / "experiments/t64_quality/moe_router_observer_v1.py", source_code=True),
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
        raise RuntimeError("MoE long stages blocked pending human-reviewed canary and expert telemetry")
    verify_dense_promotion(args.dense_promotion_receipt)
    exclusions = verify_refined_locked_prompt_scan(args.refined_eval_scan)
    if not args.recipe.is_file() or args.recipe.is_symlink():
        raise RuntimeError("Missing pinned matching recipe")
    r = load_recipe(args.recipe)
    if args.arm not in r["arms"]:
        raise RuntimeError("Unknown pretraining arm")
    if not args.output_root.is_dir() or args.output_root.is_symlink():
        raise RuntimeError("Output root must already exist as a real directory")
    if not args.tokenizer_json.is_file() or args.tokenizer_json.is_symlink():
        raise RuntimeError("Missing tokenizer")
    from experiments.t64_quality.preflight_english_facts_cuda_v1 import (
        TOKENIZER_SHA, ARMS, admission_reasons, competing_trainers,
        gpu_status, verify_receipt, GIB,
    )
    if (ARMS["refined"]["manifest"] != r["arms"][args.arm]["manifest_sha256"] or
            ARMS["refined"]["dir"] != r["arms"][args.arm]["data_dir"] or
            sha(args.tokenizer_json) != TOKENIZER_SHA):
        raise RuntimeError("Preflight source/tokenizer pins diverge")
    source = args.cache_root / r["arms"][args.arm]["data_dir"]
    receipt = verify_receipt(source, args.tokenizer_json, "refined")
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
    pinned["dense_promotion_receipt_sha256"] = sha(args.dense_promotion_receipt)
    pinned["refined_locked_eval_scan_sha256"] = sha(args.refined_eval_scan)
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
    from contextlib import nullcontext
    from experiments.t64_quality.moe_router_observer_v1 import RouterObserverV1
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler
    from experiments.t64_quality.t64cs_hybrid import (
        T64CSConfig, T64CSHybrid, bf16_autocast,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("No usable native CUDA backend")
    eos_token_id = frozen_eos_token_id(args.tokenizer_json)
    exp = resolved_experiment(r, args.arm)
    stage = stage_spec(r, args.stage)
    seed = exp["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = exp["torch_tf32"]
    torch.backends.cudnn.allow_tf32 = exp["torch_tf32"]
    device = torch.device("cuda")
    model = T64CSHybrid(T64CSConfig(**resolved_model(r, args.arm))).to(device)
    n_params = sum(w.numel() for w in model.parameters())
    if n_params != r["arms"][args.arm]["expected_params"]:
        raise RuntimeError(f"Unexpected MoE32 sparse geometry: {n_params} params")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=exp["lr"], betas=tuple(exp["betas"]), eps=exp["eps"],
        weight_decay=exp["weight_decay"], fused=True,
    )
    train, filtered_train_stats = build_eval_disjoint_sampler(
        source, "train", exp["seq_len"], exp["mixture"],
        eos_token_id=eos_token_id, vocab_size=8192, seed=seed, exclusions=exclusions)
    # All excluded documents also forbidden in source-disjoint heldout batches.
    validation = {}
    filtered_val_stats = {}
    for i, fam in enumerate(exp["mixture"]):
        sampler, info = build_eval_disjoint_sampler(
            source, "val", exp["seq_len"], {fam: 1.0},
            eos_token_id=eos_token_id, vocab_size=8192,
            seed=seed + exp["validation_seed_offset"] + i,
            exclusions=exclusions)
        validation[fam] = sampler
        filtered_val_stats[fam] = info[fam]
    # No writable run directory exists until imports, model geometry, and
    # both train/validation document samplers are successfully initialized.
    # This prevents poisoned empty dirs on a failed runtime/shape check.
    state = prepare_run_directory(dest, pinned, args.resume)
    digest = contract_digest(pinned)
    latest = dest / "latest.pt"
    step0 = tokens_seen = supervised_seen = 0
    if state:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if ck.get("contract_sha256") != digest or ck.get("arch_config") != resolved_model(r, args.arm):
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
        if bool(ck["qat_enabled"]) != (step0 > qat_start_step(stage["steps"], exp["qat_start_frac"])):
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
                "params": n_params, "step": 0,
                "locked_eval_nine_document_exclusions_enforced": True,
                "excluded_train_document_stats": filtered_train_stats,
                "excluded_validation_document_stats": filtered_val_stats,
                **validate()}
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(init, sort_keys=True) + "\n")
        print(json.dumps(init), flush=True)

    for step in range(step0, stage["steps"]):
        model.enable_qat(step >= qat_start_step(stage["steps"], exp["qat_start_frac"]))
        lr = lr_schedule(step, stage["steps"], stage["warmup"], exp["lr"], exp["min_lr_frac"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        family_targets = 0
        router_report = None
        for micro in range(exp["grad_accum"]):
            x, labels, left, targets = train.batch(exp["batch_size"], device)
            family_targets += targets
            capture = (micro == exp["grad_accum"] - 1 and
                (step == 0 or (step + 1) % exp["router_log_every_steps"] == 0
                 or (step + 1) == stage["steps"]))
            observer = RouterObserverV1(model,exp["seq_len"],exp["batch_size"]) if capture else None
            with (observer if observer is not None else nullcontext()):
                with bf16_autocast(device):
                    logits, aux = model(x, left_ctx=left)
                nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                      labels.reshape(-1), ignore_index=-100)
                loss = (nll + exp["aux_coef"] * aux) / exp["grad_accum"]
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite gradient loss")
                loss.backward()
            if observer is not None:
                router_report = observer.receipt()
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
        if router_report is not None:
            record["router_actual_training"] = router_report
            if not (math.isfinite(router_report["average_expert_load_cv"])
                    and math.isfinite(router_report["average_selected_entropy"])):
                raise RuntimeError("Nonfinite live MoE router telemetry")
        if done % stage["val_interval"] == 0 or terminal:
            record.update(validate())
        if done % stage["ckpt_interval"] == 0 or terminal:
            payload = {"contract_sha256": digest, "arch_config": resolved_model(r, args.arm),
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
                atomic_checkpoint({"arch": "t64cs_hybrid", "arch_config": resolved_model(r, args.arm),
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
    ap.add_argument("--arm", choices=["moe32_e128_q25","moe32_e128_q50","moe32_e256_q25","moe32_e256_q50"], required=True)
    ap.add_argument("--stage", choices=["canary48", "pilot2000", "study20000", "extended80000"], default="canary48")
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--tokenizer-json", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, default=RECIPE)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dense-promotion-receipt", type=Path, required=True,
                    help="Explicit independently reviewed 48x128 dense English/facts paired quality gate")
    ap.add_argument("--refined-eval-scan", type=Path, required=True,
                    help="SHA-pinned four-family compiled exact 48-prompt scan; all nine affected docs excluded")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
