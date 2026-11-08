#!/usr/bin/env python3
"""Extract trained QAT tensors and a PyTorch trace; NOT a runtime asset set.

The final physical layout awaits EXPORT_ABI.md. Inputs are trusted PyTorch
checkpoints (torch.load uses pickle); never run this on untrusted files.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, build_model
from experiments.g2b_sft_design.production_p2_binding import TOKENIZER
from experiments.g2b_sft_design.templates import load_tokenizer
from scripts.export_cdb3_x5v6_v1 import quantize_matrix, pack_table

ARCH_SHA = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
FFNA_SHA = '40d571c94f1832d74e2ba55feb5d4f89743529eeb1e200226f78a28a525fddfc'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_checkpoint(path, expected_sha, config):
    if sha(path) != expected_sha:
        raise ValueError('checkpoint SHA mismatch')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if (ck.get('arch') != 't64cs_hybrid' or ck.get('qat_enabled') is not True
            or ck.get('qat_scale') != 'q15' or ck.get('qat_bits', 4) != 4):
        raise ValueError('checkpoint must be INT4 QAT with q15 stored scales')
    if asdict(T64CSConfig(**ck['arch_config'])) != asdict(T64CSConfig(**config)):
        raise ValueError('checkpoint architecture mismatch')
    if sha(path) != expected_sha:
        raise ValueError('checkpoint changed during read')
    model = build_model(config)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval(); model.enable_qat(True); model.set_qat_scale('q15')
    return model


def _raw_rows(tensor, dest):
    """All rows in trainer order, no sector padding; supports FP16 subnormals."""
    with dest.open('xb') as f:
        for start in range(0, tensor.shape[0], 4095):
            count = min(4095, tensor.shape[0] - start)
            data, info = pack_table(tensor[start:start + count], 4)
            if info['row_bytes'] != 34 or info['rows_per_sector'] != 15:
                raise ValueError('unexpected row packing')
            sectors = np.frombuffer(data, dtype=np.uint8).reshape(-1, 512)
            rows = sectors[:, :510].reshape(-1, 34)[:count]
            f.write(rows.tobytes())


def extract(model, out):
    """Extract tensors in training QAT orientation; no synthetic/prompt-only rows."""
    out = Path(out); out.mkdir(exist_ok=False, parents=True)
    entries = []
    def record(name, kind, files, **fields):
        entries.append(dict(name=name, kind=kind, files=[dict(path=p.name, sha256=sha(p), bytes=p.stat().st_size) for p in files], **fields))
    for name, t in model.state_dict().items():
        t = t.detach().cpu()
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f'nonfinite tensor: {name}')
        if name.startswith('engram.tables.'):
            if model.engram.table_bits != 4 or t.shape[1] != 64:
                raise ValueError('Engram requires 64-wide INT4 rows')
            p = out / (name + '.rows34'); _raw_rows(t, p)
            record(name, 'int4_offset_binary_be_fp16_rows', [p], shape=list(t.shape))
            continue
        expert = name.endswith(('experts.w_gate_up', 'experts.w_down'))
        matrix = (name in ('embedding.weight', 'head_a', 'head_b', 'engram.k_proj.weight', 'engram.v_proj.weight')
                  or (name.startswith('blocks.') and ('.attn.' in name or '.shared_ffn.' in name) and name.endswith('.weight')))
        if expert or matrix:
            mats = [(str(i), v.t()) for i, v in enumerate(t)] if expert else [('', t.t() if name in ('head_a', 'head_b') else t)]
            for suffix, w in mats:
                n = name + ('.expert' + suffix if expert else '')
                c, s, _ = quantize_matrix(w)
                cp, sp = out / (n + '.int4'), out / (n + '.q15')
                cp.write_bytes(c); sp.write_bytes(s)
                record(n, 'int4_q15_8x64', [cp, sp], shape=list(w.shape), source_shape=list(t.shape),
                       orientation='expert_transpose' if expert else ('transpose' if name in ('head_a', 'head_b') else 'native'))
        else:
            p = out / (name + '.npy'); np.save(p, t.numpy(), allow_pickle=False)
            record(name, 'native_tensor', [p], shape=list(t.shape), dtype=str(t.numpy().dtype))
    return entries


def reference(model, tokens, dest):
    if not tokens or len(tokens) > model.cfg.max_seq_len or any(type(x) is not int or x < 0 or x >= model.cfg.vocab_size for x in tokens):
        raise ValueError('invalid reference token sequence')
    arrays = {}; calls = [] ; hooks = []
    def hook(name):
        def capture(module, args, result):
            key = f'activation_{len(calls):05d}'
            arrays[key] = result.detach().cpu().numpy().copy()
            calls.append(dict(key=key, module=name, point='output'))
        return capture
    for i, block in enumerate(model.blocks):
        for sub in ('attn_norm', 'ffn_norm'):
            hooks.append(getattr(block, sub).register_forward_hook(hook(f'blocks.{i}.{sub}')))
    hooks.append(model.final_norm.register_forward_hook(hook('final_norm')))
    try:
        with torch.inference_mode():
            logits, _ = model(torch.tensor([tokens], dtype=torch.long))
    finally:
        for h in hooks: h.remove()
    arrays['logits'] = logits.detach().cpu().numpy(); arrays['greedy_tokens'] = logits.argmax(-1).cpu().numpy()
    np.savez(dest, **arrays)
    return calls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'checkpoint-sha', 'architecture', 'tokenizer', 'tokenizer-sha', 'tokens', 'out'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args(); arch = Path(a.architecture); tokenizer = Path(a.tokenizer)
    arch_sha = sha(arch)
    if arch_sha not in (ARCH_SHA, FFNA_SHA): raise ValueError('unknown G2-B architecture SHA')
    if a.tokenizer_sha != TOKENIZER or sha(tokenizer) != TOKENIZER: raise ValueError('tokenizer SHA mismatch')
    config = json.loads(arch.read_text())
    if load_tokenizer(tokenizer).get_vocab_size() != config['vocab_size']:
        raise ValueError('tokenizer vocabulary mismatch')
    model = read_checkpoint(a.checkpoint, a.checkpoint_sha, config)
    out = Path(a.out); entries = extract(model, out)
    tokens = json.loads(Path(a.tokens).read_text()); trace = out / 'pytorch_reference.npz'
    calls = reference(model, tokens, trace)
    if sha(a.checkpoint) != a.checkpoint_sha or sha(tokenizer) != a.tokenizer_sha or sha(arch) != arch_sha:
        raise ValueError('input changed during export')
    meta = dict(schema='g2b-qat-intermediate-v1', status='intermediate only; not runtime ABI or SD bank',
                checkpoint_sha256=a.checkpoint_sha, tokenizer_sha256=a.tokenizer_sha, architecture_sha256=arch_sha,
                tokens=tokens, tensors=entries, trace=dict(file=trace.name, sha256=sha(trace), calls=calls))
    (out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')

if __name__ == '__main__': main()
