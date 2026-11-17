#!/usr/bin/env python3
"""Run the tracked review NLL scorer with census-selected Q0.15 codes clipped to INT3."""
from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from codesign.numerics_v1 import cuda_qat


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "hot_tensors.json").read_text(encoding="utf-8"))
ORIGINAL_SHARED_C_QAT: Any = None


def clipped_linear_batched_fp64_ste(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Same Q6/Q15 path as cuda_qat.linear_batched_fp64_ste, clipping codes only."""
    cuda_qat._check_geometry(x, weight)
    rows, cols = weight.shape
    groups = (cols + 63) // 64
    tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
    source = (cuda_qat._div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
    codes = torch.round(cuda_qat._div32(tiles, source)).clamp(-8, 7).clamp(-4, 3)
    codes = codes.permute(1, 0, 2, 3).reshape(groups, rows, 64)
    scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64).T.repeat_interleave(8, dim=1)
    flat = x.detach().reshape(-1, cols)
    scale = cuda_qat._div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
    act = torch.round(flat * cuda_qat._div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191)
    act = F.pad(act, (0, groups * 64 - cols)).reshape(-1, groups, 64).permute(1, 0, 2)
    dots = torch.bmm(act.to(torch.float64), codes.to(torch.float64).transpose(1, 2)).to(torch.int64)
    total = torch.div(dots * scales[:, None, :], 512, rounding_mode="floor").sum(0, dtype=torch.int64)
    exact = cuda_qat._checked_q6(total).to(torch.float32) * (scale[:, None] / 64.0)
    exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
    surrogate = F.linear(x, weight)
    return exact + (surrogate - surrogate.detach())


@contextmanager
def clipped_shared_c_qat(model: Any, *args: Any, **kwargs: Any):
    global ORIGINAL_SHARED_C_QAT
    linear = kwargs.pop("_linear", None)
    if linear is None:
        raise ValueError("review scorer must supply its batched Q6/Q15 linear")
    weight_ptrs = {
        model.get_submodule(name.removesuffix(".weight")).weight.data_ptr()
        for name in SPEC["selected_tensors"]
    }

    def selective_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if weight.data_ptr() in weight_ptrs:
            return clipped_linear_batched_fp64_ste(x, weight)
        return linear(x, weight)

    with ORIGINAL_SHARED_C_QAT(model, *args, _linear=selective_linear, **kwargs) as active:
        yield active


def main() -> int:
    for index, arg in enumerate(sys.argv[1:]):
        if arg == "--device" and index + 2 <= len(sys.argv) and sys.argv[index + 2] != "cpu":
            raise SystemExit("INT3 review scoring is CPU-only; use --device cpu")
        if arg.startswith("--device=") and arg.split("=", 1)[1] != "cpu":
            raise SystemExit("INT3 review scoring is CPU-only; use --device cpu")

    global ORIGINAL_SHARED_C_QAT
    from codesign.numerics_v1 import shared_qat_integration
    from experiments.g2b_sft_design.cond_gap import cond_gap_nll

    ORIGINAL_SHARED_C_QAT = shared_qat_integration.shared_c_qat
    shared_qat_integration.shared_c_qat = clipped_shared_c_qat
    cond_gap_nll.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
