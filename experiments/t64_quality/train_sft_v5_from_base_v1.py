#!/usr/bin/env python3
"""Assistant-only masked SFT of SFT-v5 on top of a train_t64cs.py pretraining checkpoint.

Used by the WRX80 long queue (job L90b_sft_v5_on_L10). Does NOT replace the SHA-pinned
v12 canary launcher / train_existing_assistant_sft_v2.py (hard-wired to G11 step 80000).

Contract (principal decision 2026-10-14):
  * init: base final.pt (SHA checked), FRESH AdamW (no optimizer state carried)
  * data: SHA-pinned SFT v5 (252,886 dialogues / 270M positions; persona-free, code-free,
    exact-match screened vs the 48 locked prompts); six files re-hashed before training
  * loss: assistant-only (DocumentMaskedSamplerV2 labels are -100 on user-turn tokens)
  * chat format "User: ...\\nAssistant: ..." == eval framing; trailing EOS is a target
  * fake-quant (INT4 by default) ON from step 0 through the end (base was QAT'd at the end)
  * LR cosine with short linear warmup, grad-clip 1.0, 1 epoch ~ steps*batch*accum*seq real positions
  * checkpoints: latest.pt (resumable) + ckpt_step_N.pt (newest --keep-ckpts) + final.pt
  * receipt: sft_receipt.json (the queue writes receipt.json itself)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch

from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2, masked_next_token_nll
from experiments.t64_quality.t64cs_hybrid import bf16_autocast, build_model
from experiments.t64_quality.train_t64cs import atomic_save, lr_at, param_groups, prune_checkpoints
from experiments.t64_quality.run_clean_english_sft_cuda_v12 import (
    EXPECTED_TOKENS, EXPECTED_TRAIN, MANIFEST_SHA, TOKENIZER_SHA)

SCHEMA = "t64-sft-v5-on-pretrained-base-v1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


POLICY_FLAGS = ("english_only_no_code_screen", "math_exclusion_screen", "refusal_safety_persona_screen",
                "locked_eval_and_factual_items_screened")


def verify_data(root: Path, *, pinned: bool = True, manifest_pin: str = "") -> str:
    """Return the manifest SHA after re-hashing every compiled file. pinned=False only for unit tests.

    manifest_pin: an alternative explicit SHA pin for a NEW screened SFT corpus (matched-data experiments); it replaces
    the v5-specific count pins but still requires the frozen tokenizer and the English-only/no-code/no-math/no-refusal
    policy flags in the manifest."""
    mf = root / "build_manifest.json"
    if not mf.is_file() or mf.is_symlink():
        raise RuntimeError("SFT manifest missing")
    msha = sha256(mf)
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    if manifest_pin:
        if msha != manifest_pin or manifest.get("tokenizer_sha256") != TOKENIZER_SHA:
            raise RuntimeError("SFT manifest SHA/tokenizer differ from the pinned values")
        if any(manifest.get(f) is not True for f in POLICY_FLAGS):
            raise RuntimeError("SFT manifest lacks the required policy screen flags: " + ",".join(POLICY_FLAGS))
    elif pinned:
        if msha != MANIFEST_SHA or manifest.get("docs_by_family_split") != EXPECTED_TRAIN \
                or manifest.get("token_counts") != EXPECTED_TOKENS or manifest.get("tokenizer_sha256") != TOKENIZER_SHA:
            raise RuntimeError("SFT v5 manifest/counts/tokenizer differ from the pinned values")
        if manifest.get("programming_dialogue_quarantine") is not True \
                or manifest.get("english_facts_eval_exact_prompt_disjoint") is not True:
            raise RuntimeError("SFT v5 policy flags missing")
    for name, info in manifest["files"].items():
        p = root / name
        if Path(name).name != name or p.is_symlink() or not p.is_file() or sha256(p) != info["sha256"]:
            raise RuntimeError("SFT compiled file SHA mismatch: " + name)
    return msha


@torch.no_grad()
def heldout(model, root: Path, seq_len: int, vocab: int, device, n_batches: int, batch_size: int):
    """Assistant-token NLL on identical val windows every call (fresh seeded sampler)."""
    val = DocumentMaskedSamplerV2(root, "val", seq_len, {"dialogue": 1.0}, seed=2026, vocab_size=vocab)
    model.eval()
    tot, cnt = 0.0, 0
    for _ in range(n_batches):
        x, y, left, _n = val.batch(batch_size, device)
        with bf16_autocast(device):
            logits, _ = model(x, left_ctx=left)
        n = int((y != -100).sum().item())
        tot += float(masked_next_token_nll(logits, y)) * n
        cnt += n
    model.train()
    return tot / cnt, cnt


def train(args, device) -> dict:
    qat_scale = getattr(args, "qat_scale", "fp32")
    if qat_scale == "q15" and args.qat_bits != 4:
        raise ValueError("--qat-scale q15 requires --qat-bits 4 (CDB3 INT4 ABI)")
    save: Path = args.save_dir
    base = args.base_checkpoint
    if base.is_symlink() or not base.is_file() or sha256(base) != args.base_sha256.lower():
        raise RuntimeError("Base checkpoint missing or SHA mismatch")
    msha = verify_data(args.data_root, pinned=not args.unpinned_data_for_tests, manifest_pin=args.pinned_data_manifest_sha256.lower())

    contract = {"schema": SCHEMA, "base_sha256": args.base_sha256.lower(), "data_manifest_sha256": msha,
                "steps": args.steps, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "seq_len": args.seq_len, "lr": args.lr, "warmup": args.warmup, "min_lr_frac": args.min_lr_frac,
                "weight_decay": args.weight_decay, "qat_bits": args.qat_bits, "seed": args.seed}
    if qat_scale != "fp32":
        contract["qat_scale"] = qat_scale
    save.mkdir(parents=True, exist_ok=True)
    cfile = save / "sft_contract.json"
    if cfile.exists():
        if json.loads(cfile.read_text()) != contract:
            raise ValueError("SFT contract changed across resume")
    elif any(save.iterdir()):
        raise FileExistsError("refusing SFT in a nonempty unpinned directory")
    else:
        cfile.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")

    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(args.qat_bits)
    random_seed = args.seed
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    ck = torch.load(base, map_location="cpu", weights_only=True)
    if ck.get("arch") != "t64cs_hybrid" or ck["arch_config"].get("vocab_size") != 8192:
        raise RuntimeError("Base is not a t64cs_hybrid 8K-vocab checkpoint")
    if ck.get("qat_enabled") is not True or int(ck.get("qat_bits", 4)) != args.qat_bits:
        raise RuntimeError("Base must be a finished QAT checkpoint with matching qat_bits")
    arch_config = ck["arch_config"]
    model = build_model(arch_config)
    model.set_qat_scale(qat_scale)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.to(device)
    model.enable_qat(True)          # fake-quant ON from step 0, never turned off
    model.train()
    del ck
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay, 1.0), lr=args.lr, betas=(0.9, 0.95),
                            eps=1e-8, fused=device.type == "cuda")   # fresh optimizer
    train_s = DocumentMaskedSamplerV2(args.data_root, "train", args.seq_len, {"dialogue": 1.0},
                                      seed=args.seed, vocab_size=8192)

    start, tokens_seen, sup_seen, log_f = 0, 0, 0, None
    latest = save / "latest.pt"
    if latest.exists():
        r = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"], strict=True)
        opt.load_state_dict(r["optimizer"])
        train_s.rng.bit_generator.state = r["sampler_rng"]
        torch.set_rng_state(r["torch_rng"].cpu())
        start, tokens_seen, sup_seen = r["step"], r["tokens_seen"], r["supervised_tokens_seen"]
        print(f"[*] resumed at step {start}", flush=True)
    log_f = (save / "progress.jsonl").open("a", encoding="utf-8")

    def payload(step, with_opt):
        d = {"step": step, "tokens_seen": tokens_seen, "supervised_tokens_seen": sup_seen,
             "arch": "t64cs_hybrid", "arch_config": arch_config, "qat_enabled": model.qat_enabled,
             "model_state_dict": model.state_dict(), "base_checkpoint_sha256": args.base_sha256.lower(),
             "sft_data_manifest_sha256": msha, "sft_schema": SCHEMA}
        d["qat_scale"] = qat_scale
        if args.qat_bits != 4:
            d["qat_bits"] = args.qat_bits
        if with_opt:
            d.update(optimizer=opt.state_dict(), sampler_rng=train_s.rng.bit_generator.state,
                     torch_rng=torch.get_rng_state())
        return d

    def emit(rec):
        rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        log_f.write(json.dumps(rec) + "\n"); log_f.flush(); print(json.dumps(rec), flush=True)

    baseline = None
    if start == 0:
        baseline, bc = heldout(model, args.data_root, args.seq_len, 8192, device, args.val_batches, 16)
        emit({"step": 0, "event": "BASELINE", "heldout_assistant_nll": round(baseline, 5), "heldout_targets": bc})
    t0 = time.time()
    per_step_ctx = args.batch_size * args.seq_len * args.grad_accum
    for step in range(start, args.steps):
        lr = lr_at(step, args.steps, args.warmup, args.lr, args.lr * args.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_sup = 0
        for _ in range(args.grad_accum):
            x, y, left, n = train_s.batch(args.batch_size, device)
            with bf16_autocast(device):
                logits, aux = model(x, left_ctx=left)
            loss = (masked_next_token_nll(logits, y) + 0.01 * aux) / args.grad_accum
            loss.backward()
            step_sup += n
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_seen += per_step_ctx
        sup_seen += step_sup
        done = step + 1
        rec = None
        if done % args.log_every == 0 or done == args.steps:
            rec = {"step": done, "loss": round(float(loss.detach()) * args.grad_accum, 4), "lr": lr,
                   "grad_norm": round(float(gnorm), 3), "tokens_seen": tokens_seen,
                   "supervised_tokens_seen": sup_seen, "qat": model.qat_enabled,
                   "elapsed_s": round(time.time() - t0, 1)}
        if done % args.val_every == 0 or done == args.steps:
            v, c = heldout(model, args.data_root, args.seq_len, 8192, device, args.val_batches, 16)
            rec = rec or {"step": done}
            rec.update(heldout_assistant_nll=round(v, 5), heldout_targets=c)
        if done % args.ckpt_every == 0 or done == args.steps:
            atomic_save(payload(done, True), latest)
            name = "final.pt" if done == args.steps else f"ckpt_step_{done}.pt"
            atomic_save(payload(done, False), save / name)
            rec = rec or {"step": done}
            rec["checkpoint"] = name
            if args.keep_ckpts > 0:
                removed = prune_checkpoints(save, args.keep_ckpts)
                if removed:
                    rec["pruned"] = removed
        if rec is not None:
            emit(rec)
    log_f.close()
    final = save / "final.pt"
    if not final.is_file():
        raise RuntimeError("final.pt missing after training")
    last = [json.loads(x) for x in (save / "progress.jsonl").read_text().splitlines() if x.strip()]
    vals = [x for x in last if "heldout_assistant_nll" in x]
    rcpt = {"schema": SCHEMA, "final_checkpoint_sha256": sha256(final), "base_checkpoint_sha256": args.base_sha256.lower(),
            "sft_data_manifest_sha256": msha, "steps": args.steps, "context_positions_seen": tokens_seen,
            "supervised_tokens_seen": sup_seen, "baseline_heldout_assistant_nll": next(
                (x["heldout_assistant_nll"] for x in last if x.get("event") == "BASELINE"), baseline),
            "final_heldout_assistant_nll": vals[-1]["heldout_assistant_nll"] if vals else None,
            "qat_on_throughout": True, "qat_bits": args.qat_bits, "fresh_optimizer": True,
            "qat_scale": qat_scale,
            "args": {k: str(v) for k, v in vars(args).items()}}
    (save / "sft_receipt.json").write_text(json.dumps(rcpt, indent=2, sort_keys=True) + "\n")
    print("SFT_COMPLETE", json.dumps(rcpt), flush=True)
    return rcpt


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--base-sha256", required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2336)  # ~1.00 epoch of real positions (mean real window 226.1 of 256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--qat-bits", type=int, default=4)
    ap.add_argument("--qat-scale", choices=("fp32", "q15"), default="fp32")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--keep-ckpts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pinned-data-manifest-sha256", default="",
                    help="SHA pin for a new screened SFT corpus (replaces the SFT-v5 pins; policy flags still required)")
    ap.add_argument("--unpinned-data-for-tests", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def main():
    args = parse()
    if args.device == "cuda":
        if os.name != "nt" or not torch.cuda.is_available():
            raise RuntimeError("CUDA SFT requires native Windows WRX80")
        torch.backends.cuda.matmul.allow_tf32 = True
    elif not args.unpinned_data_for_tests:
        raise RuntimeError("CPU is for unit tests only")
    train(args, torch.device(args.device))


if __name__ == "__main__":
    main()
