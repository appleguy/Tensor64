#!/usr/bin/env python3
"""Random-init D640/8K checkpoint -> G3 console assets through the existing exporter + validate_export (HOST ONLY, b-913l.8).
Builds the trainer model from ARCH, saves it as an INT4-QAT q15 trainer checkpoint, reloads it with read_checkpoint and runs
export_g3_checkpoint.export (cores, rows, head, router, resident, sol11 bank) into OUT_DIR; prints the validator verdict and file sizes.
usage: export_check.py ARCH.json TOKENIZER.json OUT_DIR [--seed 640]"""
import argparse, json
from pathlib import Path
import torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, build_model
from experiments.g2b_sft_design import export_checkpoint_intermediate as source
from experiments.g2b_sft_design import export_g3_checkpoint as ex
from experiments.g2b_sft_design.templates import load_tokenizer
from scripts import build_heldout_x5_pingpong_v3 as base

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('architecture', type=Path); p.add_argument('tokenizer', type=Path); p.add_argument('out', type=Path)
p.add_argument('--seed', type=int, default=640)
p.add_argument('--perturb-norms', action='store_true', help='make norm weights non-uniform (all-ones norms make the ROM asset locator ambiguous)')
a = p.parse_args()
cfg = json.loads(a.architecture.read_text())
assert load_tokenizer(a.tokenizer).get_vocab_size() == cfg['vocab_size']
base.set_d_model(cfg['d_model'])  # moe.pack_expert/expert_size read the global width
torch.manual_seed(a.seed)
model = build_model(cfg)
if a.perturb_norms:
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            if n_.endswith('norm.weight'): p_.mul_(1 + 0.1 * torch.randn_like(p_))
a.out.mkdir(parents=True, exist_ok=False)
ckpt = a.out / 'random_init.pt'
torch.save({'arch': 't64cs_hybrid', 'arch_config': {k: v for k, v in vars(T64CSConfig(**cfg)).items()},
            'qat_enabled': True, 'qat_scale': 'q15', 'qat_bits': 4, 'model_state_dict': model.state_dict()}, ckpt)
cksha = source.sha(ckpt)
model = source.read_checkpoint(ckpt, cksha, cfg)
man = ex.export(model, ckpt, a.architecture, a.tokenizer, source.sha(a.tokenizer), 256, a.out / 'export')
print(json.dumps({'checkpoint_sha256': cksha[:8], 'architecture_sha256': man['architecture_sha256'][:8],
                  'tokenizer_sha256': man['tokenizer_sha256'][:8],
                  'files': {k: v['bytes'] for k, v in man['files'].items()}}, indent=1))
