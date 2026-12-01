"""Stored-scale rules shared by QAT and the CDB3 exporter (HOST).

No parameters/buffers are added to checkpoints. fp32 keeps the historical path.
"""
from functools import partial

import torch


class Q15ScaleStats:
    """Device-side counts of tile evaluations, materialized once per logged forward.

Repeated loop uses count again; loop-cached weights count only when quantized.
"""
    def __init__(self):
        self.reset()

    def reset(self, enabled=True):
        self.enabled = enabled
        self.clamped = None
        self.tiles = 0

    def record(self, rounded):
        if self.enabled:
            count = (rounded > 32767).sum().detach()
            self.clamped = count if self.clamped is None else self.clamped + count
            self.tiles += rounded.numel()


def q15_tile_scale(source_scale, *, strict=False, stats=None):
    """Round ties to even, floor to 1/32768, cap at 32767/32768.

Export fails above the rounded upper bound; training clamps and reports it.
Codes must still be selected against the unrounded FP32 source scale.
"""
    rounded = torch.round(source_scale.detach().float() * 32768)
    if strict and bool((rounded > 32767).any()):
        raise ValueError("matrix scale exceeds signed Q0.15 range")
    if stats is not None:
        stats.record(rounded)
    return rounded.clamp(1, 32767) / 32768


def fp16_row_scale(source_scale):
    """Engram row ABI: smallest positive half scale, rounded to float16."""
    return source_scale.detach().float().clamp_min(2 ** -24).half().float()


def qat_quantizer(module, fallback):
    return getattr(module, "_qat_quantize", fallback)


def set_qat_scale(model, mode):
    """Select scales for one model before applying kernel optimizations/compiling."""
    if mode not in ("fp32", "q15"):
        raise ValueError("qat_scale must be fp32 or q15")
    from experiments.t64_quality.model import fake_quantize_tile_int4
    stats = Q15ScaleStats()
    stats.reset(False)
    model._qat_scale_stats = stats
    for module in model.modules():
        module.qat_scale = mode
        if mode == "q15":
            module._qat_quantize = partial(fake_quantize_tile_int4, scale_mode=mode, stats=stats)
        elif hasattr(module, "_qat_quantize"):
            del module._qat_quantize


def qat_forward(model, forward, *args, **kwargs):
    if getattr(model, "qat_scale", "fp32") == "fp32" or not model.qat_enabled:
        return forward(*args, **kwargs)
    stats = model._qat_scale_stats
    stats.reset(model.collect_stats)
    result = forward(*args, **kwargs)
    if stats.enabled:
        model.last_stats.update(qat_q15_clamped_tiles=int(stats.clamped) if stats.clamped is not None else 0,
                                qat_q15_tile_evaluations=stats.tiles)
    return result
