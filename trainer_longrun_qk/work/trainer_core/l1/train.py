"""Unified trainer entry point for L1 R1's different data and step contract."""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import recipe_flags as RF
from .data import digest
from .model import CONTEXT, HASH_SALTS, R1, ngram_keys
from .qat import QAT

SPEC = "2f7a5e2ab6c2f37c935143cdc1b2cd91867afde4caf52e80f4ddd93d745b1b8a"


# T64_ROWADAM_COMPACT=1 (tensor64-trainspeed 12-24; the 12-21 trainperf lane's compact RowAdam, there bit-exact vs dense
# over 40 CPU steps and a full-shape checkpoint round trip, and -0.73 to -1.06 GB on the 3070, which let micro 8 fit):
# m/v/t of the exact-bigram bank 0 (rows 0 .. 2**22-1, mostly never touched) live in a growing compact buffer behind an
# int32 row map; the hashed banks stay dense. Same per-row arithmetic and order, so bit-identical. state_dict still
# returns the dense {m, v, t} layout (built on the CPU), so checkpoints and the state digest do not change. Default 0.
_ROWADAM_COMPACT = os.environ.get("T64_ROWADAM_COMPACT", "0")
assert _ROWADAM_COMPACT in ("0", "1"), _ROWADAM_COMPACT
ROWADAM_COMPACT = _ROWADAM_COMPACT == "1"


class RowAdam:
    def __init__(self, table, bank0=1 << 22):
        self.table = table
        self.compact = ROWADAM_COMPACT and type(self) is RowAdam
        if self.compact:
            self._compact_init(int(bank0))
            return
        self.m = torch.zeros_like(table)
        self.v = torch.zeros_like(table)
        self.t = torch.zeros(len(table), dtype=torch.int32, device=table.device)

    def _compact_init(self, bank0):
        table = self.table
        self.bank0 = min(bank0, len(table))
        self.m = torch.zeros_like(table[self.bank0:])
        self.v = torch.zeros_like(self.m)
        self.t = torch.zeros(len(table) - self.bank0, dtype=torch.int32, device=table.device)
        self.idx0 = torch.full((self.bank0,), -1, dtype=torch.int32, device=table.device)
        self.cap = self.used = 0
        self.m0 = table.new_zeros((0, table.size(1)))
        self.v0 = table.new_zeros((0, table.size(1)))
        self.t0 = torch.zeros(0, dtype=torch.int32, device=table.device)

    def _reserve(self, need):
        if need <= self.cap:
            return
        cap = self.cap
        while cap < need:
            cap = max(need, cap + max(65536, cap // 4))
        m0, v0 = self.table.new_zeros((cap, self.table.size(1))), self.table.new_zeros((cap, self.table.size(1)))
        t0 = torch.zeros(cap, dtype=torch.int32, device=self.table.device)
        if self.used:
            m0[:self.used].copy_(self.m0[:self.used])
            v0[:self.used].copy_(self.v0[:self.used])
            t0[:self.used].copy_(self.t0[:self.used])
        self.m0, self.v0, self.t0, self.cap = m0, v0, t0, cap

    @staticmethod
    def _step(m_old, v_old, t_old, g):
        t = t_old + 1
        m = m_old.lerp(g, .1)
        v = v_old.mul(.95).addcmul(g, g, value=.05)
        correction = (1 - .95 ** t.float()).sqrt()
        delta = (m / (1 - .9 ** t.float())[:, None]) / (v.sqrt() / correction[:, None] + 1e-8)
        return t, m, v, delta

    @torch.no_grad()
    def _compact_update(self, ids, g, lr, mult):
        small = ids < self.bank0
        if bool(small.any()):
            ids0, g0 = ids[small], g[small]
            cid = self.idx0[ids0].to(torch.int64)
            miss = cid < 0
            nnew = int(miss.sum().item())
            if nnew:
                self._reserve(self.used + nnew)
                fresh = torch.arange(self.used, self.used + nnew, dtype=torch.int64, device=ids.device)
                cid = cid.clone()
                cid[miss] = fresh
                self.idx0.index_copy_(0, ids0[miss], fresh.to(torch.int32))
                self.used += nnew
            t, m, v, delta = self._step(self.m0[cid], self.v0[cid], self.t0[cid], g0)
            self.table.index_copy_(0, ids0, self.table[ids0] - lr * mult * delta)
            self.m0.index_copy_(0, cid, m)
            self.v0.index_copy_(0, cid, v)
            self.t0.index_copy_(0, cid, t)
        big = ~small
        if bool(big.any()):
            ids1, g1 = ids[big], g[big]
            rows = ids1 - self.bank0
            t, m, v, delta = self._step(self.m[rows], self.v[rows], self.t[rows], g1)
            self.table.index_copy_(0, ids1, self.table[ids1] - lr * mult * delta)
            self.m.index_copy_(0, rows, m)
            self.v.index_copy_(0, rows, v)
            self.t.index_copy_(0, rows, t)

    def _compact_state_dict(self):
        rows, width = self.table.shape
        m = torch.zeros((rows, width), dtype=self.table.dtype)
        v = torch.zeros((rows, width), dtype=self.table.dtype)
        t = torch.zeros(rows, dtype=torch.int32)
        b0 = self.bank0
        if self.used:
            live = torch.nonzero(self.idx0 >= 0, as_tuple=False).flatten()
            slot = self.idx0[live].long()
            live = live.cpu()
            m[live], v[live], t[live] = self.m0[slot].cpu(), self.v0[slot].cpu(), self.t0[slot].cpu()
        m[b0:], v[b0:], t[b0:] = self.m.cpu(), self.v.cpu(), self.t.cpu()
        return {"m": m, "v": v, "t": t}

    def _compact_load(self, state):
        b0, t = self.bank0, state["t"]
        live = torch.nonzero(t[:b0] > 0, as_tuple=False).flatten()
        self.idx0.fill_(-1)
        self.used = 0
        self._reserve(int(live.numel()))
        self.used = int(live.numel())
        if self.used:
            device = self.table.device
            idx = torch.arange(self.used, dtype=torch.int32)
            self.idx0.index_copy_(0, live.to(device), idx.to(device))
            self.m0[:self.used].copy_(state["m"][live].to(device, self.table.dtype))
            self.v0[:self.used].copy_(state["v"][live].to(device, self.table.dtype))
            self.t0[:self.used].copy_(t[live].to(device, torch.int32))
        self.m.copy_(state["m"][b0:])
        self.v.copy_(state["v"][b0:])
        self.t.copy_(t[b0:])

    @torch.no_grad()
    def update(self, grad, coefficient, lr, mult=1.0):
        ids = grad.indices()[0]
        g = grad.values() * coefficient
        if self.compact:
            return self._compact_update(ids, g, lr, mult)
        t = self.t[ids] + 1
        m = self.m[ids].lerp(g, .1)
        v = self.v[ids].mul(.95).addcmul(g, g, value=.05)
        correction = (1 - .95 ** t.float()).sqrt()
        delta = (m / (1 - .9 ** t.float())[:, None]) / (
            v.sqrt() / correction[:, None] + 1e-8
        )
        self.table.index_copy_(0, ids, self.table[ids] - lr * mult * delta)
        self.m.index_copy_(0, ids, m)
        self.v.index_copy_(0, ids, v)
        self.t.index_copy_(0, ids, t)

    def state_dict(self):
        if self.compact:
            return self._compact_state_dict()
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, state):
        if self.compact:
            return self._compact_load(state)
        self.m.copy_(state["m"])
        self.v.copy_(state["v"])
        self.t.copy_(state["t"])


class HostRowAdam(RowAdam):
    """RowAdam when the table lives in host RAM: m, v, t are there too, and each update works on a copy of the
    rows it touches. prepare(batch) loads them, update() writes them back. The arithmetic is RowAdam's."""

    def __init__(self, rows):
        super().__init__(rows.weight)                    # m, v, t of the working rows, next to the weights
        self.rows = rows
        self.host = [torch.zeros_like(rows.master), torch.zeros_like(rows.master),
                     torch.zeros(len(rows.master), dtype=torch.int32)]

    @torch.no_grad()
    def prepare(self, batch):
        device = self.table.device
        ids, pos = (torch.as_tensor(batch[:, column], device=device, dtype=torch.long) for column in (0, 3))
        keys, present = ngram_keys(ids, pos)
        self.rows.lock(torch.unique(keys[present]))
        n = len(self.rows.ids)
        for work, master in zip((self.m, self.v, self.t), self.host):
            work[:n] = master.index_select(0, self.rows.host_ids).to(device)

    @torch.no_grad()
    def update(self, grad, coefficient, lr, mult=1.0):
        if bool(self.rows.miss):
            raise RuntimeError("host table: a forward looked up a row that prepare(batch) did not load")
        super().update(grad, coefficient, lr, mult)
        ids = self.rows.host_ids
        for work, master in zip((self.table, self.m, self.v, self.t), (self.rows.master, *self.host)):
            master.index_copy_(0, ids, work[:len(ids)].cpu())
        self.rows.ids = None

    def state_dict(self):
        return dict(zip(("m", "v", "t"), self.host))

    def load_state_dict(self, state):
        for name, master in zip(("m", "v", "t"), self.host):
            master.copy_(state[name])


def row_optimizer(model):
    return HostRowAdam(model.engram.rows) if RF.ENGRAM_HOST else RowAdam(model.engram.rows.weight)


def optimizer_name():
    choice = os.environ.get("T64_OPT", "adamw")
    if choice not in ("adamw", "muon"):
        raise ValueError(f"T64_OPT must be adamw or muon, got {choice!r}")
    return choice


# T64_MUON_FAST=1 (tensor64-trainspeed 12-24; ported from the 12-21 trainperf lane's `muon` + `mbatch` arms, which
# measured -4.4% / -5.6% per update on the 4090): Newton-Schulz with baddbmm (scale and add fused into the matmul),
# same-shape matrices orthogonalized as one bmm batch (each still its own iterate), and foreach momentum/update ops.
# Close, not bit-identical (fused rounding). Default 0.
_MUON_FAST = os.environ.get("T64_MUON_FAST", "0")
assert _MUON_FAST in ("0", "1"), _MUON_FAST
MUON_FAST = _MUON_FAST == "1"
# T64_MUON_NS_BF16=1 (tensor64-trainspeed 12-24): run the Newton-Schulz iterations in bf16, as the reference Muon does
# (KellerJordan/Muon muon.py: `X = G.bfloat16()`, "can be stably run in bfloat16 on the GPU"). Today they run in fp32
# on CUDA cores (ampere_sgemm in the 4090 trace). A real numerics change. Default 0.
_MUON_NS_BF16 = os.environ.get("T64_MUON_NS_BF16", "0")
assert _MUON_NS_BF16 in ("0", "1"), _MUON_NS_BF16
NS_DTYPE = torch.bfloat16 if _MUON_NS_BF16 == "1" else torch.float32

# Evaluate the two symmetric products in fast FP32 Muon with triangular tiles.
_MUON_FUSED_FP32 = os.environ.get("T64_MUON_FUSED_FP32", "0")
assert _MUON_FUSED_FP32 in ("0", "1"), _MUON_FUSED_FP32
MUON_FUSED_FP32 = _MUON_FUSED_FP32 == "1"


def newton_schulz5(matrix, steps=5, eps=1e-7):
    """Quintic Newton-Schulz orthogonalization over the last two dims.

    Leading dims are flattened into one bmm batch, so a 3-D expert tensor
    [experts, rows, cols] is orthogonalized in one batched call per iteration.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    if MUON_FAST:
        return _newton_schulz5_fused(matrix, steps, eps, a, b, c)
    shape = matrix.shape
    rows, cols = shape[-2], shape[-1]
    x = matrix.reshape(-1, rows, cols).to(NS_DTYPE).contiguous()
    transposed = rows > cols
    if transposed:
        x = x.transpose(1, 2).contiguous()
    x = x / (x.norm(dim=(1, 2), keepdim=True) + eps)
    for _ in range(steps):
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = b * gram + c * torch.bmm(gram, gram)
        x = a * x + torch.bmm(poly, x)
    if transposed:
        x = x.transpose(1, 2)
    return x.reshape(shape)


def _newton_schulz5_fused(matrix, steps, eps, a, b, c):
    shape = matrix.shape
    rows, cols = shape[-2], shape[-1]
    x = matrix.reshape(-1, rows, cols).to(NS_DTYPE)
    transposed = rows > cols
    if transposed:
        x = x.transpose(1, 2)
    use_syrk = (
        MUON_FUSED_FP32 and matrix.ndim == 4 and x.is_cuda and x.dtype == torch.float32
        and x.shape[-2:] in ((128, 512), (256, 512))
        and torch.get_float32_matmul_precision() == "highest" and not torch.is_autocast_enabled()
        and torch.cuda.get_device_capability(x.device) in ((8, 6), (8, 9))
    )
    if use_syrk:
        from .muon_syrk import symmetric_product

    x = x / (x.norm(dim=(1, 2), keepdim=True) + eps)
    for _ in range(steps):
        if use_syrk:
            gram = symmetric_product(x)
            poly = symmetric_product(gram, alpha=c, beta=b)
        else:
            gram = torch.bmm(x, x.transpose(1, 2))
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a, alpha=1.0)
    if transposed:
        x = x.transpose(1, 2)
    return x.reshape(shape)


class Muon(torch.optim.Optimizer):
    """Muon: Nesterov momentum and Newton-Schulz orthogonalization for matrix params."""

    def __init__(self, params, lr=0.0, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.1):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            if MUON_FAST:
                self._fast_group(group, lr, momentum, weight_decay)
                continue
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - momentum)
                update = grad.lerp(buf, momentum) if group["nesterov"] else buf
                ortho = newton_schulz5(update, steps=group["ns_steps"])
                # Match the empirical RMS of AdamW's update: orthogonalized X has
                # elementwise RMS ~ 1/sqrt(max(rows, cols)), and AdamW's m/sqrt(v)
                # RMS is ~0.2, so scale by 0.2 * sqrt(max(rows, cols)).
                scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                if weight_decay:
                    p.mul_(1 - lr * weight_decay)
                p.add_(ortho.to(p.dtype), alpha=-lr * scale)
        return loss

    def _fast_group(self, group, lr, momentum, weight_decay):
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        if any(p.grad.is_sparse for p in params):
            raise RuntimeError("Muon does not support sparse gradients")
        grads = [p.grad for p in params]
        bufs = []
        for p in params:
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            bufs.append(state["momentum_buffer"])
        torch._foreach_lerp_(bufs, grads, 1 - momentum)
        updates = torch._foreach_lerp(grads, bufs, momentum) if group["nesterov"] else bufs
        buckets = {}
        for p, update in zip(params, updates):
            buckets.setdefault((tuple(p.shape), p.dtype), []).append((p, update))
        for (shape, dtype), items in buckets.items():
            stack = items[0][1].unsqueeze(0) if len(items) == 1 else torch.stack([u for _, u in items])
            ortho = newton_schulz5(stack, steps=group["ns_steps"]).to(dtype)
            scale = 0.2 * math.sqrt(max(shape[-2], shape[-1]))
            ps = [p for p, _ in items]
            if weight_decay:
                torch._foreach_mul_(ps, 1 - lr * weight_decay)
            torch._foreach_add_(ps, list(ortho.unbind(0)), alpha=-lr * scale)


class MuonAdamW:
    """Composite optimizer: Muon for matrices, AdamW for embedding, norms and gains."""

    def __init__(self, muon, adamw):
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def step(self, closure=None):
        self.muon.step()
        self.adamw.step()
        return None

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])


def pkm_optimizer_groups(model):
    """The learned lookup trains under AdamW only, never Muon, without weight decay: keys and query, then values."""
    named = [(n, p) for n, p in model.named_parameters() if n.startswith("pkm.")]
    if not named:
        return [], []
    keys = [p for n, p in named if n != "pkm.values"]
    values = [p for n, p in named if n == "pkm.values"]
    return keys + values, [{"params": keys, "weight_decay": 0, "lr_mult": RF.PKM_KEY_MULT},
                           {"params": values, "weight_decay": 0, "lr_mult": RF.PKM_VALUE_MULT}]


def gate_optimizer_params(model):
    """Attention-gate weights and biases, in named_parameters order. They go in their own groups, appended after all others,
    so a save without the gate keeps its optimizer positions (training/module.py grafts the new groups on load)."""
    named = list(model.named_parameters())
    return ([p for n, p in named if n.endswith(".attention.gate_weight")],
            [p for n, p in named if n.endswith(".attention.gate_bias")])


def optimizers(model):
    choice = optimizer_name()
    sparse = model.engram.rows.weight
    gate_w, gate_b = gate_optimizer_params(model)
    gated = {id(p) for p in gate_w + gate_b}
    engram_nowd = {"engram.key.weight", "engram.value.weight"} if RF.ENGRAM_NOWD else set()
    if choice == "adamw":
        wd, no_decay, router = [], [], []
        for name, param in model.named_parameters():
            if param is sparse or name.startswith("pkm.") or id(param) in gated:
                continue
            if name in engram_nowd:
                no_decay.append(param)
            elif param.ndim >= 2 and name not in {"embedding.weight", "engram.filter",
                                                  "attention_gain", "ffn_gain", "reread_gain", "pass_bias"}:
                if RF.ROUTER_LR != 1.0 and name.endswith(".router.weight"):
                    router.append(param)
                else:
                    wd.append(param)
            else:
                no_decay.append(param)
        groups = [{"params": wd, "weight_decay": .1}]
        if router:
            groups.append({"params": router, "weight_decay": .1, "lr_mult": RF.ROUTER_LR})
        groups.append({"params": no_decay, "weight_decay": 0})
        own, pkm_groups = pkm_optimizer_groups(model)
        groups += pkm_groups
        if gate_w:  # decayed like q; bias undecayed
            groups += [{"params": gate_w, "weight_decay": .1}, {"params": gate_b, "weight_decay": 0}]
        adam = torch.optim.AdamW(
            groups, betas=(.9, .95), eps=1e-8, fused=model.embedding.weight.is_cuda,
        )
        return adam, row_optimizer(model), no_decay + wd + router + own + gate_w + gate_b
    wd, no_decay = [], []
    for name, param in model.named_parameters():
        if param is sparse or name.startswith("pkm.") or id(param) in gated:
            continue
        if param.ndim >= 2 and name not in {"embedding.weight", "engram.filter",
                                           "attention_gain", "ffn_gain", "reread_gain", "pass_bias"}:
            wd.append((name, param))
        else:
            no_decay.append((name, param))
    muon_params = [p for name, p in wd if not name.endswith(".router.weight")
                   and name not in engram_nowd]
    muon_nowd = [p for name, p in wd if name in engram_nowd]
    adam_wd = [p for name, p in wd if name.endswith(".router.weight")]
    muon_groups = [{"params": muon_params, "weight_decay": .1}]
    if muon_nowd:
        muon_groups.append({"params": muon_nowd, "weight_decay": 0})
    if gate_w:  # as the q matrix it extends in the authors' code: Muon, same decay
        muon_groups.append({"params": gate_w, "weight_decay": .1})
    muon = Muon(muon_groups, lr=0.0)
    router_group = {"params": adam_wd, "weight_decay": .1}
    if RF.ROUTER_LR != 1.0:
        router_group["lr_mult"] = RF.ROUTER_LR
    own, pkm_groups = pkm_optimizer_groups(model)
    gate_groups = [{"params": gate_b, "weight_decay": 0}] if gate_b else []
    adam = torch.optim.AdamW(
        [router_group, {"params": [p for _, p in no_decay], "weight_decay": 0}, *pkm_groups, *gate_groups],
        betas=(.9, .95), eps=1e-8, fused=model.embedding.weight.is_cuda,
    )
    return MuonAdamW(muon, adam), row_optimizer(model), [p for _, p in no_decay] + [p for _, p in wd] + own + gate_w + gate_b


def train_step(model, dense, sparse, params, batch, micro, step, device, lr=None):
    targets = int(batch[:, 4].sum())
    if not targets:
        return None
    if RF.ENGRAM_HOST:
        sparse.prepare(batch)
    model.zero_grad(set_to_none=True)
    load = torch.zeros_like(model.route_ema, dtype=torch.int64)
    ce_sum = torch.zeros((), device=device)
    for start in range(0, len(batch), micro):
        chunk = batch[start:start + micro]
        if not chunk[:, 4].any():
            continue
        x, y, seg, pos, mask = torch.as_tensor(chunk, device=device, dtype=torch.long).unbind(1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x, seg, pos)
        if len(out) == 3:
            logits, counts, extra = out
        else:
            logits, counts = out
            extra = ()
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        masked = mask.flatten()
        loss = ce * masked
        for logits_v in extra:
            ce_v = F.cross_entropy(logits_v.flatten(0, 1), y.flatten(), reduction="none")
            loss = loss + RF.DS * (ce_v * masked)
        loss = loss.sum()
        (loss / targets).backward()
        ce_sum.add_(loss.detach())
        load.add_(counts)
    grad = model.engram.rows.weight.grad
    if grad is not None:
        grad = grad.coalesce()
    squares = [p.grad.float().norm().square() for p in params if p.grad is not None]
    if grad is not None and not RF.ENGRAM_CLIP:
        squares.append(grad.values().float().norm().square())
    norm = torch.stack(squares).sum().sqrt()
    loss_value, norm_value = (torch.stack((ce_sum / targets, norm))).tolist()
    if not (math.isfinite(loss_value) and math.isfinite(norm_value)):
        raise RuntimeError(f"nonfinite loss or grad at step {step}")
    if lr is None:
        lr = .0003 * min(step / 256, 1)
    coefficient = min(1.0, 1.0 / max(norm_value, 1e-6))
    torch._foreach_mul_([p.grad for p in params if p.grad is not None], coefficient)
    for group in dense.param_groups:
        group["lr"] = lr * group.get("lr_mult", 1.0)
    dense.step()
    if grad is not None:
        sparse.update(grad, coefficient, lr, mult=RF.ENGRAM_LR)
    model.balance(load)
    return {"loss": loss_value, "grad_norm": norm_value, "lr": lr, "valid_targets": targets,
            "live_inputs": int((batch[:, 2] >= 0).sum()), "routed_slots_by_site": load.sum(1).tolist()}


def batch_digest(data, cursor):
    return hashlib.sha256(data[cursor:cursor + 256].tobytes()).hexdigest()


def atomic_save(run, state):
    staging, final = run / ".checkpoint.tmp", run / "latest.pt"
    with staging.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(staging, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--micro", default=8, type=int)
    ap.add_argument("--steps", default=256, type=int)
    ap.add_argument("--checkpoint-every", default=16, type=int)
    ap.add_argument("--seed", default=73, type=int)
    ap.add_argument("--refinement", default=128, choices=(64, 128), type=int)
    ap.add_argument("--gqa", action="store_true")
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--qat", default="none", choices=("none", "w4", "full"))
    ap.add_argument("--qat-start", default=0, type=int)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if min(a.micro, a.steps, a.checkpoint_every) < 1:
        ap.error("positive step and batch sizes required")
    if a.qat_start < 0:
        ap.error("--qat-start must be non-negative")
    qat = QAT.mode(a.qat)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    a.run.mkdir(parents=True, exist_ok=a.resume)
    manifest = a.data / "manifest.json"
    raw = a.data / "train.npy"
    manifest_sha = digest(manifest)
    if json.loads(manifest.read_text())["train"]["sha256"] != digest(raw):
        raise RuntimeError("training data differs from pinned manifest")
    data = np.load(raw, mmap_mode="r")
    identity = {"spec": SPEC, "manifest": manifest_sha, "ctx": CONTEXT, "passes": 3,
                "reads": 21, "slots": 18, "refinement": a.refinement, "micro": a.micro,
                "gqa": a.gqa, "grouped": a.grouped, "seed": a.seed, "salts": HASH_SALTS,
                "torch": str(torch.__version__),
                "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    opt = optimizer_name()
    if opt != "adamw":
        identity["opt"] = opt
    identity.update(RF.identity_fields())
    if qat is not None:
        identity["qat"] = {"mode": a.qat, "start": a.qat_start}
    print(json.dumps({"event": "initializing", "pid": os.getpid(), **identity}), flush=True)
    model = R1(a.refinement, gqa=a.gqa, grouped=a.grouped).to(device)
    dense, sparse, params = optimizers(model)
    cursor, step, live, supervised = 0, 0, 0, 0
    if a.resume:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(a.run / "latest.pt", map_location="cpu", weights_only=True)
        cursor, step, live, supervised = state["progress"]
        if identity != state["identity"] or batch_digest(data, cursor) != state["next_batch"]:
            raise RuntimeError("checkpoint identity or next batch differs")
        model.load_state_dict(state["model"])
        dense.load_state_dict(state["dense"])
        sparse.load_state_dict(state["sparse"])
        torch.set_rng_state(state["rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        if qat is not None and step >= a.qat_start:
            model.qat = qat
    else:
        (a.run / "run-meta.json").write_text(json.dumps(identity, indent=2) + "\n")
    (a.run / "trainer.pid").write_text(f"{os.getpid()}\n")
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    while step < a.steps and cursor + 256 <= len(data) and not stop:
        started = time.monotonic()
        if qat is not None:
            model.qat = qat if step + 1 >= a.qat_start else None
        batch = np.array(data[cursor:cursor + 256])
        cursor += 256
        metrics = train_step(model, dense, sparse, params, batch, a.micro, step + 1, device)
        if metrics is None:
            continue
        step += 1
        live += metrics["live_inputs"]
        supervised += metrics["valid_targets"]
        elapsed = time.monotonic() - started
        print(json.dumps({"event": "update", "step": step, **metrics, "live_total": live,
                          "targets_total": supervised, "seconds": elapsed,
                          "targets_per_second": metrics["valid_targets"] / elapsed,
                          "peak_bytes": torch.cuda.max_memory_allocated()
                          if torch.cuda.is_available() else 0}), flush=True)
        if step == 1 or step % a.checkpoint_every == 0 or step == a.steps or stop or cursor + 256 > len(data):
            atomic_save(a.run, {"model": model.state_dict(), "dense": dense.state_dict(),
                                 "sparse": sparse.state_dict(), "identity": identity,
                                 "progress": (cursor, step, live, supervised),
                                 "next_batch": batch_digest(data, cursor), "rng": torch.get_rng_state(),
                                 "cuda_rng": torch.cuda.get_rng_state()
                                  if torch.cuda.is_available() else torch.get_rng_state()})
            print(json.dumps({"event": "checkpoint", "step": step, "next_batch": batch_digest(data, cursor)}),
                  flush=True)
    print(json.dumps({"event": "finished", "step": step, "live": live, "targets": supervised,
                      "stopped": stop, "exhausted": cursor + 256 > len(data)}), flush=True)


if __name__ == "__main__":
    main()
