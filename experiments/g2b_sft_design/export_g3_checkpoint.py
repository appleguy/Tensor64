#!/usr/bin/env python3
"""Export a trusted trained G2-B checkpoint into G3 ABI assets (HOST/UNCLEAN).

Structural validation is not proof of checkpoint/runtime numerical equivalence.
A complete export requires full production-size model and Engram tables. Never
substitute a synthetic model, prompt-only bank, or truncated table.
"""
from __future__ import annotations
import argparse
import json
import struct
from pathlib import Path
import numpy as np
import torch

from codesign.tools.sol11_sd_bank import architecture_geometry, build as build_bank
from experiments.g2b_sft_design import export_checkpoint_intermediate as source
from experiments.g2b_sft_design.templates import load_tokenizer
from scripts import build_heldout_x5_pingpong_v3 as base
from scripts import x5v6_moe as moe
from scripts.build_g3_champ16k_runtime_v1 import packed_rows
from scripts.export_cdb3_x5v6_v1 import quantize_matrix, append_aligned

D640_ARCH_SHA = '315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf'
D640_TOKENIZER_SHA = '27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611'
ALLOWED_ARCH_TOKENIZER = {
    (source.ARCH_SHA, source.TOKENIZER),
    (source.FFNA_SHA, source.TOKENIZER),
    (D640_ARCH_SHA, D640_TOKENIZER_SHA),
}


def matrix(w):
    c, s, _ = quantize_matrix(w.contiguous())
    return c, s


def f32(t):
    a = t.detach().cpu().float().numpy()
    if not np.isfinite(a).all(): raise ValueError('nonfinite float tensor')
    return a.astype('>f4').tobytes()


def resident(model, context):
    """Compact resident: empty embedding sections, final norm and context RoPE."""
    if context not in (128, 256) or context > model.cfg.max_seq_len:
        raise ValueError('unsupported runtime context')
    inv = 1.0 / (model.cfg.rope_base ** (torch.arange(0, 64, 2).float() / 64))
    angles = torch.outer(torch.arange(context).float(), inv)
    values = [b'', b'', f32(model.final_norm.weight), f32(angles.cos()), f32(angles.sin())]
    blob = bytearray(64); blob[:16] = b'T64X5R01' + struct.pack('>II', 5, 0)
    for i, data in enumerate(values):
        offset = append_aligned(blob, data)
        struct.pack_into('>II', blob, 16 + 8*i, offset, len(data))
    return bytes(blob)


def common_assets(model, context):
    """Return the checkpoint-derived input, head, projection and router files."""
    cfg = model.cfg
    if cfg.vocab_size not in (16384, 8192) or (cfg.head_rank, cfg.head_tied_input) != (128, False) or cfg.d_model not in (512, 640):
        raise ValueError('unsupported input/head geometry')
    ec, es = matrix(model.embedding.weight)
    ac, asc = matrix(model.head_a.t()); bc, bsc = matrix(model.head_b.t())
    # Fuse before quantization: tile boundaries remain aligned at 512 rows.
    fused = torch.cat((model.engram.k_proj.weight, model.engram.v_proj.weight), dim=0)
    kc, ks = matrix(fused)
    norms = f32(model.engram.h_norm.weight) + f32(model.engram.k_norm.weight)
    router = f32(model.lookahead.default_h) + f32(model.lookahead.early_norm.weight)
    router += b''.join(f32(r.weight) for r in model.routers)
    return {'g3_rows.bin': packed_rows(ec, es, cfg.d_model, cfg.vocab_size), 'z3_head.bin': ac + asc + bc + bsc,
            'engram_kv_fused.bin': kc + ks, 'engram_norms.bin': norms,
            'g3_router.bin': router, 'x5_resident.bin': resident(model, context)}


def layer_group(model, group):
    cfg = model.cfg; width = cfg.expert_ffn_hidden
    base.set_d_model(cfg.d_model)
    shared_records, banks = [], []
    for local in range(2):
        i = group * 2 + local; blk = model.blocks[i]; buf = bytearray()
        weights = (blk.attn.q_proj.weight, blk.attn.k_proj.weight, blk.attn.v_proj.weight,
                   blk.attn.o_proj.weight, blk.shared_ffn.gate_proj.weight,
                   blk.shared_ffn.up_proj.weight, blk.shared_ffn.down_proj.weight)
        for w in weights:
            c, s = matrix(w)
            append_aligned(buf, c); append_aligned(buf, s)
        for t in (blk.attn_norm.weight, blk.ffn_norm.weight,
                  model.step_embed.weight[group*4+local], model.step_embed.weight[group*4+2+local]):
            append_aligned(buf, f32(t))
        buf.extend(b'\0' * (-len(buf) % 64)); shared_records.append(bytes(buf))
        bank = []
        for e in range(cfg.num_experts):
            gu = blk.experts.w_gate_up[e]; down = blk.experts.w_down[e]
            mats = {}
            for name, w in [('wg', gu[:, :width].t()), ('wu', gu[:, width:].t()), ('wd', down.t())]:
                c, s = matrix(w); mats[name+'.codes'] = c; mats[name+'.scales'] = s
            bank.append(mats)
        banks.append(bank)
    header = bytearray(64); header[:16] = b'T64X5G02' + struct.pack('>II', 2, 0)
    for local, rec in enumerate(shared_records):
        off = append_aligned(header, rec); struct.pack_into('>II', header, 16+8*local, off, len(rec))
    return moe.make_group(bytes(header), banks, cfg.num_experts, width)


def export(model, checkpoint, architecture, tokenizer, tokenizer_sha, context, out, tokens=None):
    out = Path(out); geometry = architecture_geometry(Path(architecture))
    if ((model.cfg.shared_ffn_hidden, model.cfg.expert_ffn_hidden) !=
            (geometry['shared_ffn_hidden'], geometry['expert_ffn_hidden']) or
            (model.cfg.shared_ffn_hidden, model.cfg.expert_ffn_hidden) not in ((704, 640), (448, 384), (576, 512), (576, 384))):
        raise ValueError('unsupported FFN widths')
    if model.cfg.d_model != geometry['d_model']:
        raise ValueError('d_model mismatch')
    base.set_d_model(model.cfg.d_model)
    if [x.shape[0] for x in model.engram.tables] != geometry['rows']:
        raise ValueError('checkpoint Engram prime row geometry mismatch')
    cksha = source.sha(checkpoint); archsha = source.sha(architecture)
    out.mkdir(parents=True, exist_ok=False)
    for name, blob in common_assets(model, context).items(): (out/name).write_bytes(blob)
    for g in range(5): (out/f'x5v6_core_{g}.bin').write_bytes(layer_group(model, g))
    # Keep every trainer row in the packer's source order; no prompt subset.
    row_dir = out/'trained_rows'; row_dir.mkdir(); tables = []
    for i, table in enumerate(model.engram.tables):
        path = row_dir/f'table{i}.rows34'; source._raw_rows(table, path); tables.append(path)
    build_bank(Path(checkpoint), tables, out/'sol11_bank.bin', synthetic=False, geometry=geometry)
    if source.sha(checkpoint) != cksha or source.sha(architecture) != archsha or source.sha(tokenizer) != tokenizer_sha:
        raise ValueError('input changed during export')
    names = list(common_assets_names()) + [f'x5v6_core_{g}.bin' for g in range(5)] + ['sol11_bank.bin', 'sol11_bank.bin.json']
    files = {name: {'bytes': (out/name).stat().st_size, 'sha256': source.sha(out/name)} for name in names}
    manifest = dict(schema='t64-g3-export-v1', checkpoint_sha256=cksha, architecture_sha256=archsha,
                    tokenizer_sha256=tokenizer_sha, context=context, files=files,
                    numerical_equivalence='NOT established; structural validation is not a C oracle match')
    if tokens is not None:
        trace = out/'pytorch_reference.npz'
        calls = source.reference(model, tokens, trace)
        manifest['pytorch_reference'] = {'path': trace.name, 'sha256': source.sha(trace), 'tokens': tokens, 'calls': calls}
    path = out/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import validate
        validate(out, Path(checkpoint), Path(architecture))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return manifest


def common_assets_names():
    return ('g3_rows.bin', 'z3_head.bin', 'engram_kv_fused.bin', 'engram_norms.bin', 'g3_router.bin', 'x5_resident.bin')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint', 'checkpoint-sha', 'architecture', 'tokenizer', 'tokenizer-sha', 'out'):
        p.add_argument('--'+n, required=True)
    p.add_argument('--context', type=int, choices=(128,256), default=256)
    p.add_argument('--tokens', help='JSON array of token IDs for the PyTorch reference trace')
    a = p.parse_args(); arch = Path(a.architecture); tokenizer = Path(a.tokenizer)
    arch_sha = source.sha(arch); tok_sha = source.sha(tokenizer)
    if arch_sha not in (source.ARCH_SHA, source.FFNA_SHA, D640_ARCH_SHA): raise ValueError('unknown architecture')
    if a.tokenizer_sha != tok_sha or (arch_sha, tok_sha) not in ALLOWED_ARCH_TOKENIZER: raise ValueError('tokenizer mismatch')
    cfg = json.loads(arch.read_text())
    if load_tokenizer(tokenizer).get_vocab_size() != cfg['vocab_size']: raise ValueError('vocabulary mismatch')
    model = source.read_checkpoint(a.checkpoint, a.checkpoint_sha, cfg)
    tokens = json.loads(Path(a.tokens).read_text()) if a.tokens else None
    export(model, Path(a.checkpoint), arch, tokenizer, a.tokenizer_sha, a.context, Path(a.out), tokens)

if __name__ == '__main__': main()
