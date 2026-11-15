#!/usr/bin/env python3
"""G3 export for review_checkpoint.sh: export_g3_checkpoint.export (as exp-chat1m1996) with the run's own pins.

export_g3_checkpoint.main() accepts only the D512/16K production architecture and tokenizer; this checks the files against the
host profile's ARCH_SHA / TOK_SHA instead, so D512/16K and D640/8K go through the same exporter.
usage: export_ckpt.py --checkpoint F --checkpoint-sha S --architecture F --architecture-sha S --tokenizer F --tokenizer-sha S --out DIR"""
import argparse
import json
from pathlib import Path

from experiments.g2b_sft_design import export_checkpoint_intermediate as source
from experiments.g2b_sft_design import export_g3_checkpoint as ex
from experiments.g2b_sft_design.templates import load_tokenizer
from scripts import build_heldout_x5_pingpong_v3 as base

p = argparse.ArgumentParser(description=__doc__)
for n in ('checkpoint', 'checkpoint-sha', 'architecture', 'architecture-sha', 'tokenizer', 'tokenizer-sha', 'out'):
    p.add_argument('--' + n, required=True)
a = p.parse_args()
arch, tok = Path(a.architecture), Path(a.tokenizer)
if source.sha(arch) != a.architecture_sha or source.sha(tok) != a.tokenizer_sha:
    raise ValueError('architecture or tokenizer differs from the host profile pin')
cfg = json.loads(arch.read_text())
if load_tokenizer(tok).get_vocab_size() != cfg['vocab_size']:
    raise ValueError('vocabulary mismatch')
if cfg['d_model'] != 512:
    base.set_d_model(cfg['d_model'])  # moe.pack_expert/expert_size read the global width (D640 trees only)
model = source.read_checkpoint(a.checkpoint, a.checkpoint_sha, cfg)
ex.export(model, Path(a.checkpoint), arch, tok, a.tokenizer_sha, 256, Path(a.out), None)
