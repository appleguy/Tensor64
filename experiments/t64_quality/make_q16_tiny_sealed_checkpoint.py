#!/usr/bin/env python3
"""Write the fixed-seed tiny trainer-format checkpoint used by test_q16_score_checkpoint_v1.py.

Python is used because the checkpoint is a PyTorch artifact. The model is NOT the Q16 compact trunk
(vocab 64, d_model 64); it only exercises scalar/batched parity of the adapter. The test pins the file SHA256.
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

OUT = Path(__file__).resolve().parent / "q16_tiny_sealed_checkpoint.pt"


def main() -> None:
    torch.manual_seed(20261024)
    cfg = T64CSConfig(vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, max_seq_len=256,
                      n_physical_layers=2, loops=1, shared_ffn_hidden=128, use_moe=False, use_engram=False)
    model = T64CSHybrid(cfg)
    ckpt = {"arch": T64CSHybrid.arch_name, "arch_config": asdict(cfg),
            "model_state_dict": model.state_dict(), "qat_enabled": False}
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists; pass --force to overwrite")
    torch.save(ckpt, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
