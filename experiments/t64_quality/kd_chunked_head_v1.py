"""Position-chunked output head and per-position KD loss.

The forward path evaluates the existing tied or factorized head a few positions
at a time and retains only scalar-per-position loss terms. Backward recomputes
the head and loss, then applies the full-position linear backward once so head
parameter gradients keep the same reduction geometry as the unchunked head.
"""
from __future__ import annotations

import contextlib
from typing import Sequence

import torch
import torch.nn.functional as F

from experiments.t64_quality.kd_loss_v1 import _bucket_log_probs


_TIED = 0
_FACTORIZED = 1


def _head(hidden: torch.Tensor, weight_a: torch.Tensor, weight_b: torch.Tensor, head_mode: int) -> torch.Tensor:
    if head_mode == _TIED:
        return F.linear(hidden, weight_a)
    return F.linear(F.linear(hidden, weight_a.t()), weight_b.t())


def _loss_terms(logits: torch.Tensor, y: torch.Tensor, topi: torch.Tensor,
                q: torch.Tensor, tail: torch.Tensor, valid: torch.Tensor, lam: float):
    """The per-position expressions used by kd_mixed_loss, before its full-batch sum."""
    lg = logits.float()
    lse = torch.logsumexp(lg, dim=-1)
    lab = y != -100
    safe_y = torch.where(lab, y, torch.zeros_like(y))
    ce = lse - lg.gather(-1, safe_y[..., None]).squeeze(-1)
    got, log_tail = _bucket_log_probs(lg, topi)
    kd = -(q * got).sum(-1) - tail * log_tail
    m = (valid & lab).to(lg.dtype)
    mixed = (1.0 - lam * m) * ce + lam * m * kd
    return ce, kd, m, mixed, lab


def _autocast_state(device_type: str) -> tuple[bool, torch.dtype | None]:
    try:
        enabled = torch.is_autocast_enabled(device_type)
        dtype = torch.get_autocast_dtype(device_type)
    except (AttributeError, TypeError):
        if device_type == "cuda":
            enabled = torch.is_autocast_enabled()
            dtype = torch.get_autocast_gpu_dtype()
        elif device_type == "cpu":
            enabled = torch.is_autocast_cpu_enabled()
            dtype = torch.get_autocast_cpu_dtype()
        else:
            enabled, dtype = False, None
    return bool(enabled), dtype


def _autocast(device_type: str, enabled: bool, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def _autocast_disabled(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()


class _PositionChunkedKDHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, y, topi, q, tail, valid, weight_a, weight_b,
                chunk_tokens: int, lam: float, head_mode: int):
        if chunk_tokens < 1:
            raise ValueError("chunk_tokens must be positive")
        device_type = hidden.device.type
        autocast_enabled, autocast_dtype = _autocast_state(device_type)
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_y = y.reshape(-1)
        flat_topi = topi.reshape(flat_y.numel(), -1)
        flat_q = q.reshape(flat_y.numel(), -1)
        flat_tail = tail.reshape(-1)
        flat_valid = valid.reshape(-1)
        labelled_count = (flat_y != -100).sum()
        labelled = labelled_count.clamp_min(1).to(torch.float32)

        mixed_parts = []
        ce_parts = []
        kd_parts = []
        mask_parts = []
        label_parts = []
        for start in range(0, flat_y.numel(), chunk_tokens):
            end = min(start + chunk_tokens, flat_y.numel())
            with _autocast(device_type, autocast_enabled, autocast_dtype):
                logits = _head(flat_hidden[start:end], weight_a, weight_b, head_mode)
            with _autocast_disabled(device_type):
                ce, kd, m, mixed, lab = _loss_terms(
                    logits, flat_y[start:end], flat_topi[start:end], flat_q[start:end],
                    flat_tail[start:end], flat_valid[start:end], lam)
                ce_for_log = F.cross_entropy(
                    logits.float(), flat_y[start:end], ignore_index=-100, reduction="none")
                if lam == 0.0:
                    # The trainer's schedule endpoint uses its CE mean directly.
                    mixed = ce_for_log
            mixed_parts.append(mixed)
            ce_parts.append(ce_for_log)
            kd_parts.append(kd)
            mask_parts.append(m)
            label_parts.append(lab)

        mixed_all = torch.cat(mixed_parts)
        ce_all = torch.cat(ce_parts)
        kd_all = torch.cat(kd_parts)
        mask_all = torch.cat(mask_parts)
        label_all = torch.cat(label_parts)
        valid_count = mask_all.sum()
        loss = (mixed_all * label_all.to(torch.float32)).sum() / labelled
        if lam == 0.0:
            loss = F.nll_loss(-ce_all.unsqueeze(-1), torch.where(label_all, torch.zeros_like(flat_y), flat_y),
                              ignore_index=-100, reduction="mean")
        nll = F.nll_loss(-ce_all.unsqueeze(-1), torch.where(label_all, torch.zeros_like(flat_y), flat_y),
                         ignore_index=-100, reduction="mean")
        kd_mean = (kd_all * mask_all).sum() / valid_count.clamp_min(1.0)
        coverage = valid_count / labelled

        ctx.save_for_backward(hidden, flat_y, flat_topi, flat_q, flat_tail, flat_valid,
                              weight_a, weight_b, labelled)
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.lam = float(lam)
        ctx.head_mode = int(head_mode)
        ctx.device_type = device_type
        ctx.autocast_enabled = autocast_enabled
        ctx.autocast_dtype = autocast_dtype
        return loss, nll, kd_mean, coverage

    @staticmethod
    def backward(ctx, grad_loss, _grad_nll, _grad_kd_mean, _grad_coverage):
        hidden, y, topi, q, tail, valid, weight_a, weight_b, labelled = ctx.saved_tensors
        vocab = weight_a.shape[0] if ctx.head_mode == _TIED else weight_b.shape[1]
        grad_logits = None

        # One recomputed full head feeds chunk-local loss gradients. Keeping this
        # single output preserves the original head backward's matrix dimensions;
        # the large fp32 log-sum-exp and tail-bucket tensors stay chunk-local.
        with torch.enable_grad():
            hidden_req = hidden.detach().requires_grad_(ctx.needs_input_grad[0])
            weight_a_req = weight_a.detach().requires_grad_(ctx.needs_input_grad[6])
            weight_b_req = weight_b.detach().requires_grad_(ctx.needs_input_grad[7] and ctx.head_mode == _FACTORIZED)
            with _autocast(ctx.device_type, ctx.autocast_enabled, ctx.autocast_dtype):
                full_logits = _head(hidden_req, weight_a_req, weight_b_req, ctx.head_mode)
            if full_logits.shape[-1] != vocab:
                raise RuntimeError("recomputed output head vocabulary changed")
            grad_logits = torch.empty_like(full_logits)
            flat_logits = full_logits.reshape(-1, vocab)
            flat_grad_logits = grad_logits.reshape(-1, vocab)
            for start in range(0, y.numel(), ctx.chunk_tokens):
                end = min(start + ctx.chunk_tokens, y.numel())
                local_logits = flat_logits[start:end].detach().requires_grad_(True)
                with _autocast_disabled(ctx.device_type):
                    ce, kd, m, mixed, lab = _loss_terms(
                        local_logits, y[start:end], topi[start:end], q[start:end],
                        tail[start:end], valid[start:end], ctx.lam)
                    if ctx.lam == 0.0:
                        local_sum = F.cross_entropy(
                            local_logits.float(), y[start:end], ignore_index=-100, reduction="sum")
                    else:
                        local_sum = (mixed * lab.to(torch.float32)).sum()
                    local_loss = local_sum / labelled
                local_grad = torch.autograd.grad(local_loss, local_logits, grad_outputs=grad_loss)[0]
                flat_grad_logits[start:end].copy_(local_grad)

            requested = []
            requested_indices = []
            for index, tensor in ((0, hidden_req), (6, weight_a_req), (7, weight_b_req)):
                if ctx.needs_input_grad[index] and (index != 7 or ctx.head_mode == _FACTORIZED):
                    requested.append(tensor)
                    requested_indices.append(index)
            computed = torch.autograd.grad(full_logits, requested, grad_outputs=grad_logits,
                                           allow_unused=True) if requested else ()
            grads = dict(zip(requested_indices, computed))

        return (grads.get(0), None, None, None, None, None,
                grads.get(6), grads.get(7), None, None, None)


def kd_position_chunked_head_loss(hidden: torch.Tensor, y: torch.Tensor, topi: torch.Tensor,
                                  q: torch.Tensor, tail: torch.Tensor, valid: torch.Tensor,
                                  lam: float, head_weights: Sequence[torch.Tensor],
                                  chunk_tokens: int = 1024):
    """Return `(mixed, ce, kd, coverage)` using the model's tied or factorized head."""
    if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens < 1:
        raise ValueError("chunk_tokens must be a positive integer")
    if len(head_weights) == 1:
        head_mode = _TIED
        weight_a = head_weights[0]
        weight_b = weight_a.new_empty((0,))
    elif len(head_weights) == 2:
        head_mode = _FACTORIZED
        weight_a, weight_b = head_weights
    else:
        raise ValueError("head_weights must contain a tied matrix or factorized pair")
    return _PositionChunkedKDHead.apply(
        hidden, y, topi, q, tail, valid, weight_a, weight_b, chunk_tokens, float(lam), head_mode)
