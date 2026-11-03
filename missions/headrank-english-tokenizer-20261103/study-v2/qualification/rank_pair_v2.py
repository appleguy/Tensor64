#!/usr/bin/env python3
"""SCO-513 exact-draft, four-step CE rank readiness. Defaults to CPU preflight.

Never a trained-quality/physical qualification: the reused four TRAIN rows and
four source-family INNER_DEV rows are UNCLEAN research data. No new teacher
scoring, KD, model service, implicit fallback geometry, or GPU0 operation.
"""
from __future__ import annotations
import argparse
import copy
import datetime as dt
import gc
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from dataclasses import asdict
import rank_pair_core as core
import lifecycle_v2 as lifecycle

HERE = Path(__file__).resolve().parent
STEPS = 4
SEED = 20261103
MAX_ARM_SECONDS = 300
SCORING_SHA = "f59585f4c9ccefb7a903cc92952ff861d0668a75f5c2e78351358d8947b501ba"
SCORING_SUMMARY_SHA = "164ab33e48f68e06c644bb84d095f727a91617c755ba60e5d1167642e9eb313b"
COORDINATION = "SCO-396 comment cbf0d352-5391-4c01-a74e-a61450940a8e"
LAB = Path("experiments/teacher_transfer_v1/tokenizer_lab_v1")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def once(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def snapshot(repo, manifest, out):
    """Copy exact source bytes into this new private run, never edit originals."""
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if doc.get("schema") != "sco513-rank-source-pins-v1":
        raise ValueError("Wrong source manifest")
    root = out / "source"
    root.mkdir()
    for rel, expected in doc["files"].items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Nonlocal source pin")
        src, dst = repo / p, root / p
        raw = src.read_bytes()
        import hashlib
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError("Source drift: " + rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as f:
            f.write(raw)
    for package in ("experiments", "experiments/t64_quality"):
        init = root / package / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
    return root, doc


def load_inputs(args, root):
    sys.path.insert(0, str(root / LAB))
    loader = importlib.import_module("sco396_matched_real_byte_kd_v1")
    if core.sha(args.scored) != SCORING_SHA or core.sha(args.scored_summary) != SCORING_SUMMARY_SHA:
        raise ValueError("The immutable SCO-396 source receipt changed")
    train, dev, unused_teacher_map, proof = loader.choose_source_rows(
        args.scored, SCORING_SHA, args.student, args.student_map, args.scored_summary)
    del unused_teacher_map
    if (len(train) != 4 or len(dev) != 4 or
        sum(r["assistant_original_bytes"] for r in train) != 437 or
        sum(r["prompt_original_bytes"] for r in train) != 779):
        raise ValueError("Original matched four-document byte budget changed")
    # Remove teacher labels from in-memory CE data; this run computes no KD.
    for row in train:
        row.pop("teacher258", None)
    return train, dev, proof, loader


def evaluate(torch, model, rows, device):
    totals = {"text_nats": 0.0, "control_nats": 0.0, "text_bytes": 0,
              "ordinary_tokens": 0, "control_tokens": 0}
    model.eval()
    with torch.no_grad():
        for row in rows:
            x = torch.tensor([row["x"]], dtype=torch.long, device=device)
            y = torch.tensor([row["y"]], dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite fixed INNER_DEV logits")
            r = core.text_and_control_nll(torch, logits, y, row["assistant_original_bytes"])
            for key in totals:
                totals[key] += r[key]
    totals["canonical_token_path_text_bpb"] = totals["text_nats"] / (
        math.log(2) * totals["text_bytes"])
    totals["docs"] = len(rows)
    model.train()
    return totals


def run(args):
    if os.name != "nt":
        raise RuntimeError("Run on native Windows; no WSL or Mac CUDA")
    if args.gpu not in (1, 2):
        raise ValueError("Only the owner-authorized GPU1/GPU2 slots")
    if args.out.exists():
        raise FileExistsError("Use a new output directory; originals are write-once")
    if not args.out.parent.is_dir():
        raise FileNotFoundError("Private output parent must already exist")
    args.out.mkdir(mode=0o700)
    started = time.monotonic()
    lease_acquired = False
    admission = None
    primary_failed = False
    receipt = {"schema": "sco513-rank-pair-readiness-v1", "started_at_utc": now(),
               "evidence": "HOST", "accepted_quality": False, "physical_n64": False,
               "semantic_lockbox_cleared": False, "lead_coordination": COORDINATION}
    try:
        requested_pins = json.loads(args.source_manifest.read_text(encoding="utf-8"))
        rel = "missions/headrank-english-tokenizer-20261103/study-v2/qualification/"
        receipt["executed_source_attestation"] = lifecycle.attest_loaded_source(requested_pins, {
            rel + "rank_pair_v2.py": __file__,
            rel + "rank_pair_core.py": core.__file__,
            rel + "lifecycle_v2.py": lifecycle.__file__,
        })
        receipt["worker_pid"] = os.getpid()
        source, pins = snapshot(args.repo, args.source_manifest, args.out)
        sys.path.insert(0, str(source))
        train, dev, data_proof, loader = load_inputs(args, source)
        admission, ce = loader.admission, loader.ce
        admission.GPU_INDEX = args.gpu
        admission.GPU_UUID = admission.GPU_UUIDS[args.gpu]
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = admission.GPU_UUID
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        import torch
        from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
        from experiments.t64_quality import export_tile_bits_v1 as exporter
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was initialized before canonical admission")
        arch_path = source / pins["architecture_path"]
        original_arch = json.loads(arch_path.read_text(encoding="utf-8"))
        cfg = T64CSConfig(**core.validate_arch(original_arch))
        # Exact code-derived parameter count without a GPU or materialized model.
        with torch.device("meta"):
            probe = T64CSHybrid(cfg)
        params = sum(p.numel() for p in probe.parameters())
        buffers = sum(b.numel() * b.element_size() for b in probe.buffers())
        del probe
        idle_ollama = ce.verify_idle_ollama()
        pre = admission.gpu_preflight()
        lease_rows = admission.LEASE.read_text(encoding="utf-8-sig").splitlines()
        if sum(x.startswith(str(args.gpu) + "\tfree\t") for x in lease_rows) != 1:
            raise RuntimeError("Canonical target lease is not free")
        # FP32 parameters + gradients + AdamW first/second moments. Transient is
        # a conservative allowance, not a measured peak. Foreach is disabled.
        estimated_peak = params * 16 + buffers + (4 << 30)
        free = pre["gpu"]["memory_free_mib"] * (1 << 20)
        if estimated_peak > free - (2 << 30):
            raise RuntimeError("Exact draft exceeds estimated VRAM with 2 GiB reserve")
        output_free = shutil.disk_usage(args.out).free
        if output_free < max(20 << 30, params * 4 * 3 + (2 << 30)):
            raise RuntimeError("Private output disk lacks checkpoint headroom")
        receipt.update({
            "source_pins": pins, "data_proof": data_proof,
            "original_architecture": original_arch, "training_architecture": asdict(cfg),
            "training_graph_parameters": params, "training_graph_buffers_bytes": buffers,
            "vram_estimate_bytes": estimated_peak,
            "vram_estimate_not_measurement": True,
            "target_gpu": args.gpu, "target_uuid": admission.GPU_UUID,
            "preflight": pre, "idle_ollama": idle_ollama,
            "per_arm_steps": STEPS, "per_arm_original_answer_bytes": 437,
            "per_arm_original_prompt_bytes": 779,
            "per_arm_padded_training_positions": 4 * 192,
            "seed": SEED, "torch_version": torch.__version__,
            "source_tokenizer_is_historical_mellum16k_not_lightning_or_new_ascii": True,
            "native_student_role_abi_qualified": False,
            "training_compute": "same rank192 head/AdamW shapes; rank128 gradients masked",
            "total_measured_flops_equal_asserted": False,
            "retention": "Private immutable originals through 2026-11-30 and decision review",
        })
        once(args.out / "PREFLIGHT.json", receipt)
        print("SCO513_PREFLIGHT", json.dumps({
            "parameters": params, "estimated_peak_gib": estimated_peak / (1 << 30),
            "gpu": args.gpu, "bytes_per_arm": 437, "execute": args.execute,
            "source_manifest_sha256": core.sha(args.source_manifest),
        }, sort_keys=True), flush=True)
        if not args.execute:
            return
        holder = f"SCO-513-rankpair-gpu{args.gpu}-{os.getpid()}"
        admission.atomic_lease("free", holder, "SCO-513 exact-draft r128/r192 four-step readiness",
                               "SCO-396 coordinated; 437 bytes/arm; no quality claim")
        lease_acquired = True
        receipt["lease_holder"] = holder
        receipt["lease_acquired_at_utc"] = now()
        ce.ensure_ollama_still_idle(idle_ollama)
        post = admission.gpu_preflight()
        if post["gpu"]["uuid"] != admission.GPU_UUID:
            raise RuntimeError("GPU UUID changed at acquisition")
        print("SCO513_LEASE_ACQUIRED", json.dumps({
            "holder": holder, "gpu": args.gpu, "uuid": admission.GPU_UUID,
            "utc": now(), "out": str(args.out)}, sort_keys=True), flush=True)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA isolation failed after admission")
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(0.85, 0)
        torch.manual_seed(SEED)
        random.seed(SEED)
        common = T64CSHybrid(cfg)
        core.initialize_nested_head(common)
        initial = {k: v.detach() for k, v in common.state_dict().items()}
        initial_sha = core.state_digest(initial)
        body_sha = core.state_digest(initial, body_only=True)
        del common
        initial_path = args.out / "INITIAL_PRIVATE.pt"
        torch.save({"model_state_dict": initial, "config": asdict(cfg),
                    "seed": SEED, "not_deployment": True}, initial_path)
        receipt["initial_state_sha256"] = initial_sha
        receipt["initial_body_sha256"] = body_sha
        receipt["initial_checkpoint_sha256"] = core.sha(initial_path)
        reports = []
        for rank in (128, 192):
            ce.ensure_ollama_still_idle(idle_ollama)
            arm_start = time.monotonic()
            torch.manual_seed(SEED)
            random.seed(SEED)
            model = T64CSHybrid(cfg)
            model.load_state_dict(initial, strict=True)
            if core.state_digest(model.state_dict(), body_only=True) != body_sha:
                raise RuntimeError("Common body/input initialization drift")
            model.to("cuda")
            model.enable_qat(True)
            # Fixed-shape static dispatch is opt-in, not silently substituted.
            model.moe_dispatch = "legacy"
            handles = core.mask_rank_gradients(model, rank)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01,
                                   foreach=False)
            before = evaluate(torch, model, dev, "cuda")
            rows = []
            for step, record in enumerate(train, 1):
                if time.monotonic() - arm_start > MAX_ARM_SECONDS:
                    raise TimeoutError("Arm wall guard reached at step boundary")
                ce.ensure_ollama_still_idle(idle_ollama)
                x = torch.tensor([record["x"]], dtype=torch.long, device="cuda")
                y = torch.tensor([record["y"]], dtype=torch.long, device="cuda")
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, aux = model(x)
                    loss = torch.nn.functional.cross_entropy(
                        logits.float().reshape(-1, 16384), y.reshape(-1),
                        ignore_index=-100) + 0.01 * aux
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError("Nonfinite model gradient")
                active_b_grad = float(model.head_b.grad[:rank].norm())
                extra_b_grad = float(model.head_b.grad[128:].norm())
                if active_b_grad <= 0 or (rank == 128 and extra_b_grad != 0):
                    raise RuntimeError("Inactive/active factor gradient contract failed")
                if rank == 192 and step == 1 and extra_b_grad <= 0:
                    raise RuntimeError("Rank192 extension cannot learn on its first step")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                core.enforce_rank(model, rank)
                torch.cuda.synchronize()
                rows.append({"step": step, "sample_digest": record["digest"],
                             "loss_nats": float(loss.detach().cpu()),
                             "answer_bytes": record["assistant_original_bytes"],
                             "active_head_b_grad_norm": active_b_grad,
                             "extra_head_b_grad_norm": extra_b_grad,
                             "expert_drop_frac": model.last_stats.get("expert_drop_frac"),
                             "elapsed_s": time.monotonic() - arm_start})
                once(args.out / f"rank{rank}_step{step}.json", rows[-1])
                print("SCO513_STEP", json.dumps({"rank": rank, **rows[-1]}, sort_keys=True),
                      flush=True)
            after = evaluate(torch, model, dev, "cuda")
            peak = torch.cuda.max_memory_reserved()
            opt.zero_grad(set_to_none=True)
            del opt, logits, loss, x, y
            for handle in handles:
                handle.remove()
            model.cpu()
            slim = core.trim_state(model.state_dict(), rank)
            parity = core.head_parity(slim if rank == 192 else model.state_dict(), rank, exporter)
            cp = args.out / f"RANK{rank}_PRIVATE.pt"
            torch.save({"model_state_dict": slim,
                        "config": {**asdict(cfg), "head_rank": rank},
                        "source_manifest": pins, "steps": STEPS,
                        "readiness_only": True, "no_accepted_quality": True}, cp)
            reports.append({"rank": rank, "before_inner_dev": before,
                            "after_inner_dev": after, "steps": rows,
                            "exported_head_host_parity": parity,
                            "checkpoint_sha256": core.sha(cp),
                            "checkpoint_bytes": cp.stat().st_size,
                            "export_state_sha256": core.state_digest(slim),
                            "peak_reserved_bytes": peak,
                            "arm_elapsed_s": time.monotonic() - arm_start})
            del slim, model
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        receipt["arms"] = reports
        receipt["head_operations_shape_matched"] = True
        receipt["raw_byte_and_order_match"] = True
        receipt["trained_quality_qualified"] = False
    except BaseException as exc:
        primary_failed = True
        receipt["primary_failure"] = {"type": type(exc).__name__, "message": str(exc)}
        once(args.out / "FAILURE.json", {"type": type(exc).__name__, "message": str(exc),
             "utc": now(), "retained_originals": True, "accepted_quality": False})
        raise
    finally:
        receipt["finished_at_utc"] = now()
        receipt["elapsed_s"] = time.monotonic() - started
        if lease_acquired:
            # Drop runner references. On an exception traceback references can
            # outlive this scope, so the worker never releases on that path.
            model = opt = logits = loss = aux = x = y = slim = handles = None
            def cleanup():
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    return {"synchronized": True,
                            "allocated_bytes": torch.cuda.memory_allocated()}
                return {"synchronized": True, "allocated_bytes": 0}
            def release():
                admission.atomic_lease(holder, "free",
                    "SCO-513 successful rank readiness; verified zero CUDA allocation", "")
                free = any(x.startswith(str(args.gpu) + "\tfree\t") for x in
                    admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
                return {"canonical_lease_released": free, "lease_released_at_utc": now()}
            clean_release = lifecycle.finalize_owned_lease(receipt,
                primary_failed=primary_failed, cleanup=cleanup, release=release,
                write_receipt=lambda obj: once(args.out / "RUN_RECEIPT.json", obj))
            if not clean_release and not primary_failed:
                raise RuntimeError("Lease retained: native parent must verify worker exit and reap")
        else:
            once(args.out / "RUN_RECEIPT.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--scored-summary", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--student-map", type=Path, required=True)
    p.add_argument("--gpu", type=int, choices=(1, 2), default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
