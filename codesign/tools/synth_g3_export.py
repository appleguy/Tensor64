#!/usr/bin/env python3
"""Random-init, trained-shaped G3 export for D640 (and D512) footprint/layout builds (HOST ONLY, b-a7fo.1).

Shapes follow experiments/g2b_sft_design/export_g3_checkpoint.py (same layer_group/common_assets code, run on random
tensors); the Engram bank is sol11_sd_bank.synthetic_tables. Values are arbitrary: nothing here is a trained model and no
numerical-equivalence claim exists. Usage: synth_g3_export.py ARCH.json OUT_DIR [--context 256] [--seed N]
The architecture file doubles as the stand-in checkpoint (--checkpoint-out OUT_DIR/../synth_checkpoint.bin is created)."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from codesign.tools.sol11_sd_bank import architecture_geometry, synthetic_tables, build as build_bank, sha_file
from experiments.g2b_sft_design import export_g3_checkpoint as ex
from benchmarks.n64.g3_champ16k_runtime_v1.validate_export import validate
from scripts import build_heldout_x5_pingpong_v3 as base


def make_model(arch: dict, seed: int):
    g = torch.Generator().manual_seed(seed)
    d, e, sh, ew = arch['d_model'], arch['num_experts'], arch['shared_ffn_hidden'], arch['expert_ffn_hidden']
    w = lambda *shape, s=0.05: torch.randn(*shape, generator=g) * s
    ones = lambda *shape: 1.0 + 0.1 * torch.randn(*shape, generator=g)
    blocks = [NS(attn=NS(q_proj=NS(weight=w(512, d)), k_proj=NS(weight=w(128, d)), v_proj=NS(weight=w(128, d)), o_proj=NS(weight=w(d, 512))),
                 shared_ffn=NS(gate_proj=NS(weight=w(sh, d)), up_proj=NS(weight=w(sh, d)), down_proj=NS(weight=w(d, sh))),
                 attn_norm=NS(weight=ones(d)), ffn_norm=NS(weight=ones(d)),
                 experts=NS(w_gate_up=[w(d, 2 * ew) for _ in range(e)], w_down=[w(ew, d) for _ in range(e)])) for _ in range(10)]
    cfg = NS(vocab_size=16384, d_model=d, head_rank=128, head_tied_input=False, num_experts=e,
             shared_ffn_hidden=sh, expert_ffn_hidden=ew, max_seq_len=arch['max_seq_len'], rope_base=arch.get('rope_base', 10000.0))
    return NS(cfg=cfg, blocks=blocks, embedding=NS(weight=w(16384, d)), head_a=w(d, 128), head_b=w(128, 16384),
              engram=NS(k_proj=NS(weight=w(d, 512)), v_proj=NS(weight=w(d, 512)), h_norm=NS(weight=ones(d)), k_norm=NS(weight=ones(d))),
              lookahead=NS(default_h=w(d), early_norm=NS(weight=ones(d))), routers=[NS(weight=w(e, d)) for _ in range(10)],
              final_norm=NS(weight=ones(d)), step_embed=NS(weight=w(20, d)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('architecture', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--context', type=int, choices=(128, 256), default=256); p.add_argument('--seed', type=int, default=640)
    a = p.parse_args()
    geometry = architecture_geometry(a.architecture); arch = json.loads(a.architecture.read_text())
    base.set_d_model(arch['d_model'])  # moe.pack_expert/expert_size read the global width
    model = make_model(arch, a.seed)
    out = a.out; out.mkdir(parents=True, exist_ok=False)
    ckpt = out.parent / (out.name + '_synth_checkpoint.bin')
    ckpt.write_bytes(b'T64SYNTH-RANDOM-INIT' + a.seed.to_bytes(8, 'big') + a.architecture.read_bytes())
    for name, blob in ex.common_assets(model, a.context).items(): (out / name).write_bytes(blob)
    for g in range(5): (out / f'x5v6_core_{g}.bin').write_bytes(ex.layer_group(model, g))
    rows = out.parent / (out.name + '_rows'); tables = synthetic_tables(ckpt, rows, geometry=geometry)
    build_bank(ckpt, tables, out / 'sol11_bank.bin', synthetic=True, geometry=geometry)
    names = list(ex.common_assets_names()) + [f'x5v6_core_{g}.bin' for g in range(5)] + ['sol11_bank.bin', 'sol11_bank.bin.json']
    files = {n: {'bytes': (out / n).stat().st_size, 'sha256': sha_file(out / n)} for n in names}
    (out / 'manifest.json').write_text(json.dumps(dict(
        schema='t64-g3-export-v1', checkpoint_sha256=sha_file(ckpt), architecture_sha256=sha_file(a.architecture),
        context=a.context, files=files, numerical_equivalence='NONE: random-init synthetic, shape-correct only'), indent=2) + '\n')
    print(json.dumps(validate(out, ckpt, a.architecture)))


if __name__ == '__main__':
    main()
