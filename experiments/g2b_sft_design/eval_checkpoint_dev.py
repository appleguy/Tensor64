"""Score a trusted G2-B checkpoint on receipt-pinned original P2 DEV only.

This reuses the trainer's validation calculation; it never opens EVAL or writes
into the run directory. Checkpoints are trusted torch pickle inputs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from experiments.g2b_sft_design.export_checkpoint_intermediate import sha
from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT, TOKENIZER
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import validate


def score(checkpoint, checkpoint_sha, expected_step, dev_root, receipt_sha, tokenizer_path,
          tokenizer_sha, profile_dir, device, batch_size=16, compile_model=True):
    checkpoint, tokenizer_path, profile_dir = Path(checkpoint), Path(tokenizer_path), Path(profile_dir)
    if sha(checkpoint) != checkpoint_sha or sha(tokenizer_path) != tokenizer_sha:
        raise ValueError('checkpoint or tokenizer SHA mismatch')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ck.get('step') != expected_step or ck.get('arch') != 't64cs_hybrid':
        raise ValueError('checkpoint step or architecture mismatch')
    if sha(checkpoint) != checkpoint_sha:
        raise ValueError('checkpoint changed during read')
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    apply_qat_bits(int(ck.get('qat_bits', 4)))
    cfg = T64CSConfig(**ck['arch_config'])
    model = T64CSHybrid(cfg).to(device)
    model.set_qat_scale(ck.get('qat_scale', 'fp32'))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    if ck.get('qat_enabled'):
        model.enable_qat(True)
    del ck
    tokenizer = load_tokenizer(tokenizer_path)
    seq_len = 256
    left_len = max(2, max(cfg.engram_v2.get('orders', (2, 3))) - 1) if cfg.engram_v2 else 2
    dev = P2AdmittedDev(dev_root, receipt_sha, tokenizer_sha, tokenizer, seq_len, left_len)
    # validate expects the production replay's nested reader for complete-DEV BPB.
    dev.g2b_p2_dev = dev
    if compile_model:
        # Match the production trainer's inference-relevant PerfArgs.
        from experiments.t64_quality import kernel_optimizations as kopt
        model.device_telemetry = True
        model.moe_telemetry_log_only = True
        model.s2_no_sync = True
        model.moe_dispatch = 'static'
        for block in model.blocks:
            if block.experts is not None:
                block.experts.dispatch_mode = 'static'
        kopt.apply_optimizations(model, cfg, ['defer_telemetry', 'moe_telemetry_log_only',
            's2_no_sync', 'fused_ce_chunked', 'moe_fast_compact', 'engram_vector_hash',
            'pinned_prefetch'], device=device, compile_mode='model')
        model = torch.compile(model)
    profile_dir.mkdir(parents=True, exist_ok=False)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.no_grad(), torch.profiler.profile(activities=activities) as prof:
        metrics = validate(model, dev, device, 2**31 - 1, batch_size)
    prof.export_chrome_trace(str(profile_dir / 'trace.json'))
    if not dev.complete_dev or 'val_bpb_general' not in metrics:
        raise ValueError('DEV was not completely scored')
    return {'schema': 'g2b-checkpoint-dev-v1', 'role': 'DEV', 'step': expected_step,
            'checkpoint_sha256': checkpoint_sha, 'dev_manifest_sha256': dev.dev_sha,
            'scored_utf8_bytes': dev.scored_utf8_bytes, 'metrics': metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint', 'checkpoint-sha', 'dev-root', 'tokenizer', 'profile-dir', 'output'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    result = score(a.checkpoint, a.checkpoint_sha, a.step, a.dev_root, P2_RECEIPT,
                   a.tokenizer, TOKENIZER, a.profile_dir, torch.device(a.device), a.batch_size)
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2); f.write('\n')

if __name__ == '__main__':
    main()
