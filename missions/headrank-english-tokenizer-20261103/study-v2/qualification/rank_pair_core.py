"""Source-pinned rank-128/192 experiment primitives; no GPU work at import.

Both training arms use rank-192 GEMM and AdamW tensor shapes. Rank 128 masks
the last 64 factor columns/rows; export removes that training-only padding.
This matches scheduled head operations, not measured total FLOPs or wall time.
"""
from __future__ import annotations
import ctypes
import hashlib
import math
from pathlib import Path

BASE_RANK = 128
PADDED_RANK = 192


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_bytes(t):
    t = t.detach().cpu().contiguous()
    n = t.numel() * t.element_size()
    raw = (ctypes.c_ubyte * n).from_address(t.data_ptr())
    # Keep the tensor alive until the consumer has finished using the memory.
    return t, memoryview(raw).cast("B")


def state_digest(state, body_only=False):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if body_only and name in ("head_a", "head_b"):
            continue
        tensor, raw = tensor_bytes(value)
        h.update((name + "\0" + str(tensor.dtype) + "\0" +
                  str(tuple(tensor.shape)) + "\0").encode())
        for start in range(0, len(raw), 8 << 20):
            h.update(raw[start:start + (8 << 20)])
    return h.hexdigest()


def validate_arch(cfg):
    if cfg.get("head_tied_input") is not False:
        raise ValueError("Output-rank isolation requires separate dense input embeddings")
    if cfg.get("head_rank") != 128 or cfg.get("vocab_size") != 16384 or cfg.get("d_model") != 512:
        raise ValueError("This readiness protocol accepts the original 16K/d512/r128 draft")
    if cfg.get("train_loops_min", 0) or cfg.get("train_loops_mean", 0):
        raise ValueError("Stochastic depth is not in this rank comparison")
    if cfg.get("loops_train_range") is not None:
        raise ValueError("Random depth is not in this rank comparison")
    return {**cfg, "head_rank": PADDED_RANK}


def initialize_nested_head(model):
    import torch
    if model.cfg.head_tied_input or model.cfg.head_rank != PADDED_RANK:
        raise ValueError("Expected an untied rank-192 training graph")
    with torch.no_grad():
        # Extra A starts random; B starts zero so both initial functions match.
        # A_extra has zero initial gradient; B_extra can learn on the first step.
        model.head_b[BASE_RANK:].zero_()


def mask_rank_gradients(model, active_rank):
    import torch
    if active_rank not in (BASE_RANK, PADDED_RANK):
        raise ValueError("This protocol is restricted to ranks 128 and 192")
    ma = torch.ones_like(model.head_a)
    mb = torch.ones_like(model.head_b)
    ma[:, active_rank:] = 0
    mb[active_rank:] = 0
    handles = [
        model.head_a.register_hook(lambda grad: grad * ma),
        model.head_b.register_hook(lambda grad: grad * mb),
    ]
    return handles


def enforce_rank(model, active_rank):
    import torch
    with torch.no_grad():
        model.head_b[active_rank:].zero_()


def trim_state(state, active_rank):
    if active_rank not in (BASE_RANK, PADDED_RANK):
        raise ValueError("Unsupported rank")
    out = dict(state)
    out["head_a"] = state["head_a"][:, :active_rank].contiguous()
    out["head_b"] = state["head_b"][:active_rank].clone().contiguous()
    return out


def text_and_control_nll(torch, logits, labels, text_bytes):
    """Canonical-token-path text BPB, with EOS/control loss reported separately."""
    import torch.nn.functional as F
    if text_bytes <= 0:
        raise ValueError("Original assistant bytes must be positive")
    terms = F.cross_entropy(logits.float().reshape(-1, 16384),
                            labels.reshape(-1), ignore_index=-100,
                            reduction="none").reshape_as(labels)
    ordinary = labels >= 2  # pinned historical Mellum EOS0/PAD1 ABI only
    controls = (labels >= 0) & (labels < 2)
    text_nats = float(terms[ordinary].sum().detach().cpu())
    control_nats = float(terms[controls].sum().detach().cpu())
    return {"text_nats": text_nats, "control_nats": control_nats,
            "text_bytes": text_bytes, "ordinary_tokens": int(ordinary.sum()),
            "control_tokens": int(controls.sum()),
            "canonical_token_path_text_bpb": text_nats / (math.log(2) * text_bytes)}


def head_parity(state, active_rank, exporter):
    """HOST export/trim check; not an RSP integer-accumulation/N64 parity claim."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.t64_quality.model import fake_quantize_tile_int4

    a, b = state["head_a"].float().cpu(), state["head_b"].float().cpu()
    if active_rank == 128 and torch.count_nonzero(b[128:]).item():
        raise ValueError("Rank-128 export contains live padded factors")
    gen = torch.Generator(device="cpu").manual_seed(513128192)
    hidden = torch.randn((8, 512), generator=gen)
    q = fake_quantize_tile_int4
    ref = F.linear(F.linear(hidden, q(a.t())), q(b.t()))
    slim = F.linear(F.linear(hidden, q(a[:, :active_rank].t())),
                    q(b[:active_rank].t()))
    diff = float((ref - slim).abs().max())
    if not torch.allclose(ref, slim, rtol=3e-5, atol=3e-6):
        raise RuntimeError("Padded-vs-trimmed FP32 fake-QAT head mismatch")

    def array(t):
        keep, raw = tensor_bytes(t.float())
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(tuple(keep.shape))

    payloads, decoded = {}, {}
    for label, matrix in (("A", a[:, :active_rank].t()),
                          ("B", b[:active_rank].t())):
        arr = array(matrix)
        for fmt in ("fp16", "q15"):
            payload = exporter.pack_tiles(arr, 4, fmt)
            reconstructed = exporter.unpack_tiles(payload, *arr.shape, scale_format=fmt)
            payloads[label + "_" + fmt] = {
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            decoded[label + "_" + fmt] = reconstructed
    outputs = {}
    for fmt in ("fp16", "q15"):
        packed_out = array(hidden) @ decoded["A_" + fmt].T @ decoded["B_" + fmt].T
        float_ref = array(slim)
        outputs[fmt] = {
            "max_abs_logit_delta_to_fake_qat": float(np.max(np.abs(packed_out - float_ref))),
            "argmax_agreement_of_8_fixed_features": int(
                np.count_nonzero(np.argmax(packed_out, axis=-1) ==
                                 np.argmax(float_ref, axis=-1))),
        }
    return {
        "evidence": "HOST",
        "active_rank": active_rank,
        "padded_vs_trimmed_fp32_fake_qat_max_abs": diff,
        "padded_vs_trimmed_fp32_fake_qat_pass": True,
        "actual_packed_matrices": payloads,
        "packed_reconstruction_differences": outputs,
        "scale_quantization_parity_to_fp32_qat_asserted": False,
        "n64_q15_accumulator_or_physical_parity_proven": False,
        "ordinary_features": 8,
        "feature_seed": 513128192,
    }
