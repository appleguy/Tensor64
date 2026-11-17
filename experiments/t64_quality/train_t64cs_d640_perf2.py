#!/usr/bin/env python3
"""Non-disruptive D640 alternative: preserve RNG micro-draws while fusing GPU work.

perf2: copy of train_t64cs_d640_perf.py (95df5cd0) plus three opt-in levers, each behind its own flag:
  --perf-route-fullgraph  router and Q15 stats free of graph breaks (combine with --compile-fullgraph to assert);
  --perf-cudagraphs additionally compiles with mode reduce-overhead and stable grad buffers.
  --perf-q15-cache        fake-quantized Q15 weights computed once per optimizer step per weight (global optimizer
                          step post-hook refresh, pre-hook stale check); bitwise-identical forward, identity STE.
  --perf-async-save       periodic latest.pt: host snapshot, background torch.save + fsync + atomic rename, at most
                          one save in flight; pause/stop/final/ckpt_step saves stay synchronous and ordered after it.
  --perf2-self-test       CPU check of the three levers (cache exactness, fullgraph compile, overlapped save resume).

The live train_t64cs_d640.py is left untouched. --perf-coalesce=2 replaces each
pair of original sampler draws (B=16) with a single B=32 forward/backward and
halves the gradient accumulation count, preserving the number and exact order
of tokens per optimizer update. Checkpoint/model/optimizer formats are unchanged.

MoE batch-level balance/capacity statistics are not mathematically additive;
test numerical drift and only A/B live hardware at a lead-approved checkpoint.
"""
from __future__ import annotations

import argparse
import io
import json
import linecache
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality import train_t64cs_d640 as baseline


def coalesced_draw(draw, batch_size: int, factor: int):
    if factor < 1 or batch_size < 1 or batch_size % factor:
        raise ValueError("coalesce factor must divide the effective batch size")
    if factor == 1:
        return draw(batch_size)
    chunks = [draw(batch_size // factor) for _ in range(factor)]
    return tuple(
        (torch.cat([chunk[i] for chunk in chunks], dim=0)
         if chunks[0][i] is not None else None)
        for i in range(len(chunks[0]))
    )


def _option_value(args, flag: str) -> tuple[int, int]:
    indices = [i for i, x in enumerate(args) if x == flag or x.startswith(flag + "=")]
    if len(indices) != 1:
        raise ValueError(f"expected exactly one explicit {flag}")
    idx = indices[0]
    if args[idx] == flag:
        return idx + 1, int(args[idx + 1])
    return idx, int(args[idx].split("=", 1)[1])


def _set_value(args, idx: int, flag: str, value: int):
    args[idx] = f"{flag}={value}" if args[idx].startswith(flag + "=") else str(value)


def _patch_sampler(factor: int):
    orig = baseline.MixtureSampler.batch

    def grouped(self, batch_size, device, rank=0, world_size=1):
        return coalesced_draw(
            lambda small: orig(self, small, device, rank=rank, world_size=world_size),
            batch_size, factor,
        )

    baseline.MixtureSampler.batch = grouped


# --- Lever 3: fullgraph-safe router and Q15 statistics (--perf-route-fullgraph) ---------------------------------

def _qat_forward_nosync(model, forward, *args, **kwargs):
    """qat_scales.qat_forward without int(stats.clamped): the count stays a device scalar in last_stats and
    stats_for_log materializes it outside the compiled region (removes the Tensor.item() graph break)."""
    if getattr(model, "qat_scale", "fp32") == "fp32" or not model.qat_enabled:
        return forward(*args, **kwargs)
    stats = model._qat_scale_stats
    stats.reset(model.collect_stats)
    result = forward(*args, **kwargs)
    if stats.enabled:
        model.last_stats.update(qat_q15_clamped_tiles=stats.clamped if stats.clamped is not None else 0,
                                qat_q15_tile_evaluations=stats.tiles)
    return result


def _route_masked(self, router, h, collect_stats=True, valid=None):
    """T64CSHybrid._route with the padding mask applied arithmetically instead of by boolean indexing, so no
    data-dependent shapes reach Dynamo. The unmasked path is the original code (already static)."""
    if valid is None:
        return _ROUTE_ORIG(self, router, h, collect_stats=collect_stats)
    from experiments.t64_quality.t64cs_hybrid import no_autocast
    with no_autocast(h.device):
        logits = F.linear(h.float(), self.routers[router].weight.float())
    probs = logits.softmax(-1)
    w, idx = probs.topk(self.cfg.top_k, dim=-1)
    m = valid.to(torch.float32)
    count = m.sum()
    ptop = (w.detach().float() * m.unsqueeze(1)).sum() / (count * w.shape[1]) if collect_stats else None
    if self.cfg.top_k > 1 or not self.cfg.moe_top1_raw_gate:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
    elif self.cfg.moe_top1_st_gate:
        w = w / w.detach().clamp_min(1e-9)
    e = self.cfg.num_experts
    nv = count.clamp_min(1)
    frac = (F.one_hot(idx, e) * m.view(-1, 1, 1)).sum(0).float() / (nv * self.cfg.top_k)
    balance = e * (frac * ((probs * m.unsqueeze(1)).sum(0) / count)).sum()
    z = (torch.logsumexp(logits, dim=-1).pow(2) * m).sum() / count
    return idx, w, balance, z, ptop


_ROUTE_ORIG = None


def _install_route_fullgraph():
    global _ROUTE_ORIG
    from experiments.t64_quality import t64cs_hybrid as H
    H.qat_forward = _qat_forward_nosync
    _ROUTE_ORIG = H.T64CSHybrid._route
    H.T64CSHybrid._route = _route_masked
    stats_for_log = H.T64CSHybrid.stats_for_log

    def stats_int(self, *a, **k):
        out = stats_for_log(self, *a, **k)
        if isinstance(out, dict) and isinstance(out.get("qat_q15_clamped_tiles"), float):
            out["qat_q15_clamped_tiles"] = int(out["qat_q15_clamped_tiles"])
        return out

    H.T64CSHybrid.stats_for_log = stats_int


# --- Lever 4: Q15 fake-quant cached once per optimizer step per weight (--perf-q15-cache) -----------------------
# The q15 forward is w_quant.detach() + (w - w.detach()): the value depends only on the weight value and the
# gradient is the identity. Caching w_quant per weight and recomputing it after every optimizer step therefore
# gives bitwise-identical forward values and identical backward. Logged (collect_stats) forwards bypass the cache
# so Q15 clamp statistics still count every evaluation.

_Q15_ATTR = "_t64_q15_cache"
_Q15_STATE = {"model": None, "params": [], "versions": {}, "refreshes": 0}


def _q15_base_value(base, w):
    kw = {k: v for k, v in base.keywords.items() if k != "stats"}
    return base.func(w.detach(), *base.args, **kw)


def _make_cached_q15(base):
    stats = base.keywords.get("stats")

    def cached(w, *args, **kwargs):
        buf = getattr(w, _Q15_ATTR, None)
        if buf is None or args or kwargs or (stats is not None and stats.enabled):
            return base(w, *args, **kwargs)
        wf = w.float()
        return buf + (wf - wf.detach())

    cached._t64_base = base
    return cached


def _fq_stacked_cached(w, quantize=None):
    base = getattr(quantize, "_t64_base", None)
    buf = getattr(w, _Q15_ATTR, None)
    stats = base.keywords.get("stats") if base is not None else None
    if buf is None or base is None or (stats is not None and stats.enabled):
        return _FQ_STACKED_ORIG(w, quantize)
    e, din, dout = w.shape
    wt = w.float().transpose(1, 2).reshape(e * dout, din)
    return (buf + (wt - wt.detach())).view(e, dout, din).transpose(1, 2)


_FQ_STACKED_ORIG = None


def _q15_candidates(model):
    """(param, is_stacked) for the weights the QAT call sites pass directly to the quantizer."""
    from experiments.t64_quality import t64cs_hybrid as H
    out = []
    for mod in model.modules():
        if isinstance(mod, H.SwiGLU):
            out += [(mod.gate_proj.weight, False), (mod.up_proj.weight, False), (mod.down_proj.weight, False)]
        elif isinstance(mod, H.StreamedExpertPool):
            out += [(mod.w_gate_up, True), (mod.w_down, True)]
        elif all(isinstance(getattr(mod, n, None), torch.nn.Linear) for n in ("q_proj", "k_proj", "v_proj", "o_proj")):
            out += [(getattr(mod, n).weight, False) for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
    if getattr(model, "embedding", None) is not None and not model.cfg.head_tied_input:
        out.append((model.embedding.weight, False))
    seen, uniq = set(), []
    for p, stacked in out:
        if id(p) not in seen and p.dim() == (3 if stacked else 2):
            seen.add(id(p))
            uniq.append((p, stacked))
    return uniq


@torch.no_grad()
def _q15_refresh(opt=None):
    model = _Q15_STATE["model"]
    if model is None or not model.qat_enabled:
        return
    base = getattr(model._qat_quantize, "_t64_base", None)
    if base is None:
        return
    owned = None
    if opt is not None:
        owned = {id(p) for g in opt.param_groups for p in g["params"]}
    for p, stacked in _Q15_STATE["params"]:
        if owned is not None and id(p) not in owned:
            continue
        if stacked:
            e, din, dout = p.shape
            value = _q15_base_value(base, p.transpose(1, 2).reshape(e * dout, din))
        else:
            value = _q15_base_value(base, p)
        buf = getattr(p, _Q15_ATTR, None)
        if buf is None or buf.shape != value.shape or buf.device != value.device:
            setattr(p, _Q15_ATTR, value)
        else:
            buf.copy_(value)
        _Q15_STATE["versions"][id(p)] = p._version
    _Q15_STATE["refreshes"] += 1


def _q15_check(opt, args, kwargs):
    """Before every optimizer step: any cached weight changed outside optimizer.step would have been read stale."""
    for p, _ in _Q15_STATE["params"]:
        v = _Q15_STATE["versions"].get(id(p))
        if v is not None and p._version != v:
            raise RuntimeError("perf-q15-cache: a cached weight was modified outside optimizer.step; refusing stale QAT")


def _q15_post(opt, args, kwargs):
    _q15_refresh(opt)


def _install_q15_cache():
    global _FQ_STACKED_ORIG
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    from experiments.t64_quality import t64cs_hybrid as H
    _FQ_STACKED_ORIG = H._fq_stacked
    H._fq_stacked = _fq_stacked_cached
    set_scale = H.T64CSHybrid.set_qat_scale

    def set_qat_scale(self, mode):
        set_scale(self, mode)
        if mode != "q15":
            return
        cached = _make_cached_q15(self._qat_quantize)
        for module in self.modules():
            module._qat_quantize = cached
        _Q15_STATE["model"] = self
        _Q15_STATE["params"] = _q15_candidates(self)
        print(f"[perf2] q15_cache weights={len(_Q15_STATE['params'])} "
              f"elements={sum(p.numel() for p, _ in _Q15_STATE['params'])}", flush=True)

    H.T64CSHybrid.set_qat_scale = set_qat_scale
    register_optimizer_step_pre_hook(_q15_check)
    register_optimizer_step_post_hook(_q15_post)


# --- Lever 6: overlapped periodic latest.pt (--perf-async-save) ------------------------------------------------

class _AsyncLatest:
    """Host snapshot (reused, pinned buffers) then torch.save + fsync + atomic rename in one background thread."""

    def __init__(self, save_fn, pin):
        self.save_fn, self.pin = save_fn, pin
        self.thread, self.error, self.host = None, None, {}

    def join(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            err, self.error = self.error, None
            raise RuntimeError("background latest.pt save failed") from err

    def _snap(self, obj, key, memo):
        import copy
        if isinstance(obj, torch.Tensor):
            if id(obj) in memo:
                return memo[id(obj)]
            buf = self.host.get(key)
            if buf is None or buf.shape != obj.shape or buf.dtype != obj.dtype:
                buf = torch.empty(obj.shape, dtype=obj.dtype, pin_memory=self.pin and obj.is_cuda)
                self.host[key] = buf
            buf.copy_(obj.detach(), non_blocking=obj.is_cuda)
            memo[id(obj)] = buf
            return buf
        if isinstance(obj, dict):
            from collections import OrderedDict
            cls = obj.__class__ if obj.__class__ in (dict, OrderedDict) else dict
            out = cls((k, self._snap(v, key + (k,), memo)) for k, v in obj.items())
            if hasattr(obj, "_metadata"):
                out._metadata = copy.deepcopy(obj._metadata)
            return out
        if type(obj) in (list, tuple):
            return type(obj)(self._snap(v, key + (i,), memo) for i, v in enumerate(obj))
        return copy.deepcopy(obj)

    def snapshot(self, obj):
        snap = self._snap(obj, (), {})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return snap

    def start(self, snap, path, generations):
        def run():
            began = time.monotonic()
            try:
                self.save_fn(snap, path, generations=generations)
                print(f"[perf2] async latest.pt written bytes {Path(path).stat().st_size} "
                      f"write_seconds {time.monotonic() - began:.2f}", flush=True)
            except BaseException as err:  # surfaced on the next join
                self.error = err

        self.thread = threading.Thread(target=run, name="t64-async-latest", daemon=False)
        self.thread.start()


_ASYNC = None


def _periodic_latest_caller(path, pause_file):
    """True only for the periodic --ckpt-every-minutes save_latest call; pause/stop/final/ckpt saves stay sync."""
    if Path(path).name != "latest.pt" or (pause_file is not None and Path(pause_file).exists()):
        return False
    caller = sys._getframe(2)  # _periodic_latest_caller <- atomic_save <- save_latest <- main
    main = caller.f_back
    if caller.f_code.co_name != "save_latest" or main is None or main.f_locals.get("stop_signal"):
        return False
    return "ckpt_every_minutes" in linecache.getline(main.f_code.co_filename, main.f_lineno - 1)


def _install_async_save(pause_file):
    global _ASYNC
    orig = baseline.atomic_save
    _ASYNC = _AsyncLatest(orig, pin=torch.cuda.is_available())

    def atomic_save(obj, path, generations=1):
        _ASYNC.join()  # at most one save in flight; every other save is ordered after it
        if not _periodic_latest_caller(path, pause_file):
            return orig(obj, path, generations=generations)
        _ASYNC.start(_ASYNC.snapshot(obj), path, generations)

    baseline.atomic_save = atomic_save
    write_text = Path.write_text

    def ordered_write_text(self, *a, **k):
        if self.name == "PAUSED":  # PAUSED promises a complete latest.pt
            _ASYNC.join()
        return write_text(self, *a, **k)

    Path.write_text = ordered_write_text


def _perf2_self_test():
    """CPU: Q15 cache exactness, masked router equivalence, fullgraph compile, async save + resume."""
    import copy
    import tempfile
    from experiments.t64_quality import t64cs_hybrid as H
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits

    torch.set_num_threads(min(4, torch.get_num_threads()))
    apply_qat_bits(4)
    cfg = H.T64CSConfig(
        vocab_size=128, max_seq_len=16, d_model=64, n_heads=2, n_kv_heads=1,
        head_dim=32, n_physical_layers=2, loops=2, n_groups=2,
        shared_ffn_hidden=72, num_experts=4, expert_ffn_hidden=64,
        top_k=1, capacity_factor=2.0, use_moe=True, use_engram=False,
        route_mode="per_layer", kv_share_loops=True,
    )
    result = {}

    def build(seed=1996):
        torch.manual_seed(seed)
        m = H.T64CSHybrid(cfg).train()
        m.set_qat_scale("q15")
        m.enable_qat(True)
        m.s2_no_sync = True
        return m

    def batch(step):
        g = torch.Generator().manual_seed(500 + step)
        t = torch.randint(2, cfg.vocab_size, (4, 11), generator=g)
        return t[:, 2:10], t[:, 3:11], t[:, :2]

    def train(model, opt, steps, start=0):
        losses = []
        for step in range(start, start + steps):
            opt.zero_grad(set_to_none=True)
            for micro in range(2):
                model.collect_stats = step == start and micro == 1  # one logged (cache-bypass) forward
                x, y, left = batch(step * 2 + micro)
                logits, aux = model(x, left_ctx=left)
                loss = (F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1)) + 0.01 * aux) / 2
                loss.backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return losses

    def adamw(m):
        return torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

    # Lever 4: identical runs with and without the cache (the cache is installed globally; detach it per model).
    plain = build()
    base = plain._qat_quantize._t64_base
    for mod in plain.modules():
        mod._qat_quantize = base
    cached = build()
    _Q15_STATE["model"], _Q15_STATE["params"] = cached, _q15_candidates(cached)
    lp, lc = train(plain, adamw(plain), 4), train(cached, adamw(cached), 4)
    result["q15_cache"] = {
        "refreshes": _Q15_STATE["refreshes"], "weights": len(_Q15_STATE["params"]),
        "max_loss_abs": max(abs(a - b) for a, b in zip(lp, lc)),
        "max_parameter_abs": max(float((a - b).abs().max()) for a, b in zip(plain.parameters(), cached.parameters())),
    }
    stale = max(float((getattr(p, _Q15_ATTR) - _q15_base_value(cached._qat_quantize._t64_base,
                 p if not s else p.transpose(1, 2).reshape(-1, p.shape[1]))).abs().max())
                for p, s in _Q15_STATE["params"])
    result["q15_cache"]["cache_vs_fresh_after_step"] = stale
    # Lever 3: masked router arithmetic equals boolean-index original; compiled forward+backward fullgraph.
    h = torch.randn(32, cfg.d_model)
    valid = torch.rand(32) > 0.3
    a, b = _ROUTE_ORIG(cached, 0, h, valid=valid), _route_masked(cached, 0, h, valid=valid)
    result["route_masked_max_abs"] = max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b))
    torch._dynamo.reset()
    compiled = torch.compile(cached, fullgraph=True)
    for stats_on in (False, True, False):
        cached.collect_stats = stats_on
        x, y, left = batch(99)
        logits, aux = compiled(x, left_ctx=left)
        (logits.float().mean() + aux).backward()
    result["fullgraph_compile"] = "ok"
    # Lever 6: overlapped save while training continues, then resume from the file.
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        path = Path(tmp) / "latest.pt"
        opt = adamw(cached)
        train(cached, opt, 1, start=10)
        payload = {"model_state_dict": cached.state_dict(), "optimizer": opt.state_dict(), "step": 11}
        expect = copy.deepcopy(payload)
        saver = _AsyncLatest(baseline.atomic_save, pin=False)
        saver.start(saver.snapshot(payload), path, 2)
        train(cached, opt, 2, start=11)  # mutate live weights while the write is in flight
        saver.join()
        ck = torch.load(path, weights_only=False)
        diff = max(float((ck["model_state_dict"][k] - v).abs().max()) for k, v in expect["model_state_dict"].items())
        resumed = build(seed=7)
        resumed.load_state_dict(ck["model_state_dict"])
        ropt = adamw(resumed)
        ropt.load_state_dict(ck["optimizer"])
        ref = build(seed=8)
        ref.load_state_dict(expect["model_state_dict"])
        refopt = adamw(ref)
        refopt.load_state_dict(expect["optimizer"])
        _Q15_STATE["model"] = None  # compare both resumed models on the uncached path
        lr_, lf = train(resumed, ropt, 2, start=11), train(ref, refopt, 2, start=11)
        result["async_save"] = {
            "file_vs_snapshot_max_abs": diff, "tmp_left": (Path(tmp) / "latest.pt.tmp").exists(),
            "resume_max_loss_abs": max(abs(a - b) for a, b in zip(lr_, lf)),
            "resume_max_parameter_abs": max(float((a - b).abs().max())
                                            for a, b in zip(resumed.parameters(), ref.parameters())),
        }
    print(json.dumps(result, sort_keys=True), flush=True)
    q, s = result["q15_cache"], result["async_save"]
    # Forward values are bitwise identical; parameters may differ by fp32 ulps because autograd accumulates the
    # per-use gradients of a multiply-used weight through a shorter graph (different summation order).
    if (q["max_loss_abs"] > 1e-6 or q["max_parameter_abs"] > 1e-6 or q["cache_vs_fresh_after_step"]
            or result["route_masked_max_abs"] > 1e-5 or s["file_vs_snapshot_max_abs"] or s["tmp_left"]
            or s["resume_max_loss_abs"] or s["resume_max_parameter_abs"]):
        raise AssertionError("perf2 self-test failed")


def _self_test():
    """Three CPU AdamW/Q15 steps on an actual tiny MoE, identical sampled rows."""
    from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits

    torch.set_num_threads(2)
    apply_qat_bits(4)
    cfg = T64CSConfig(
        vocab_size=128, max_seq_len=8, d_model=64, n_heads=2, n_kv_heads=1,
        head_dim=32, n_physical_layers=2, loops=2, n_groups=1,
        shared_ffn_hidden=64, num_experts=4, expert_ffn_hidden=64,
        top_k=1, capacity_factor=2.0, use_moe=True, use_engram=False,
        route_mode="per_step", kv_share_loops=True,
    )
    torch.manual_seed(1996)
    original = T64CSHybrid(cfg).train()
    original.set_qat_scale("q15")
    original.enable_qat(True)
    # Deserialize from a checkpoint-equivalent state, not the live object.
    memory_checkpoint = io.BytesIO()
    torch.save({"model": original.state_dict()}, memory_checkpoint)
    memory_checkpoint.seek(0)
    grouped = T64CSHybrid(cfg).train()
    grouped.load_state_dict(torch.load(memory_checkpoint, weights_only=True)["model"])
    grouped.set_qat_scale("q15")
    grouped.enable_qat(True)
    for model in (original, grouped):
        model.s2_no_sync = True
        model.collect_stats = False
    opts = [
        torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95),
                          eps=1e-8, weight_decay=0.1)
        for model in (original, grouped)
    ]

    def sampler(seed):
        rng = np.random.default_rng(seed)

        def draw(batch_size):
            # Same per-call source and position draw pattern as MixtureSampler.
            sources = rng.choice(3, size=batch_size, p=[0.17, 0.53, 0.30])
            rows = np.stack([
                np.random.default_rng(int(rng.integers(0, 1000000)) + int(src))
                .integers(2, cfg.vocab_size, size=11)
                for src in sources
            ])
            t = torch.from_numpy(rows.astype(np.int64))
            return t[:, 2:10], t[:, 3:11], t[:, :2]
        return draw

    max_loss_diff, max_param_diff = 0.0, 0.0
    for step in range(3):
        base_draw, fused_draw = sampler(100 + step), sampler(100 + step)
        small = [base_draw(2) for _ in range(2)]
        large = coalesced_draw(fused_draw, 4, 2)
        for part in range(3):
            assert torch.equal(large[part], torch.cat([s[part] for s in small], dim=0))
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        old_loss = 0
        for x, y, left in small:
            logits, aux = original(x, left_ctx=left)
            loss = (F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
                    + 0.01 * aux) / 2
            old_loss += loss.detach()
            loss.backward()
        logits, aux = grouped(large[0], left_ctx=large[2])
        new_loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), large[1].reshape(-1)) + 0.01 * aux
        new_loss.backward()
        max_loss_diff = max(max_loss_diff, abs(float((old_loss - new_loss).detach())))
        for model in (original, grouped):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        param_diff = max(float((a - b).abs().max().detach())
                         for a, b in zip(original.parameters(), grouped.parameters()))
        max_param_diff = max(max_param_diff, param_diff)
    result = {"steps": 3, "sampling_exact": True, "checkpoint_roundtrip": True, "max_loss_abs": max_loss_diff,
              "max_parameter_abs": max_param_diff, "loss_tolerance_bf16": 0.01,
              "parameter_tolerance_bf16": 0.01}
    print(json.dumps(result, sort_keys=True), flush=True)
    if not max_loss_diff < 0.01 or not max_param_diff < 0.01:
        raise AssertionError("coalesced Q15 MoE training exceeded BF16-scale tolerance")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--perf-coalesce", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--perf-recompile-limit", type=int, default=32)
    parser.add_argument("--perf-self-test", action="store_true")
    parser.add_argument("--perf-route-fullgraph", action="store_true")
    parser.add_argument("--perf-cudagraphs", action="store_true")
    parser.add_argument("--perf-q15-cache", action="store_true")
    parser.add_argument("--perf-async-save", action="store_true")
    parser.add_argument("--perf2-self-test", action="store_true")
    perf, rest = parser.parse_known_args()
    if perf.perf_self_test:
        _self_test()
        return
    if perf.perf2_self_test:
        _install_route_fullgraph()
        _install_q15_cache()
        _perf2_self_test()
        return
    if perf.perf_cudagraphs:
        if not perf.perf_route_fullgraph or "--compile" not in rest or "model" not in rest:
            raise ValueError("--perf-cudagraphs requires --perf-route-fullgraph and --compile model")
        if "--compile-mode" in rest or any(a.startswith("--compile-mode=") for a in rest):
            raise ValueError("--perf-cudagraphs sets --compile-mode itself")
        rest += ["--compile-mode", "reduce-overhead", "--stable-grad-buffers"] + ([] if "--compile-fullgraph" in rest else ["--compile-fullgraph"])
    if perf.perf_route_fullgraph:
        _install_route_fullgraph()
    if perf.perf_q15_cache:
        _install_q15_cache()
    if perf.perf_async_save:
        pause = [rest[i + 1] for i, a in enumerate(rest[:-1]) if a == "--pause-file"]
        pause += [a.split("=", 1)[1] for a in rest if a.startswith("--pause-file=")]
        _install_async_save(pause[0] if pause else None)
    levers = [n for n in ("route_fullgraph", "cudagraphs", "q15_cache", "async_save") if getattr(perf, "perf_" + n)]
    print(f"[perf2] levers={','.join(levers) or 'none'}", flush=True)
    if "--help" in rest or "-h" in rest:
        sys.argv = [sys.argv[0], *rest]
        baseline.main()
        return
    if not 8 <= perf.perf_recompile_limit <= 64:
        raise ValueError("--perf-recompile-limit must be 8..64")
    if perf.perf_coalesce != 1:
        forbidden = ("--window-replay", "--kd-cache", "--v2-corpus-root",
                     "--g2b-", "--replay-", "--general-root", "--g2b-production")
        if any(arg.startswith(forbidden) for arg in rest):
            raise ValueError("micro coalescing is admitted only for the ordinary MixtureSampler")
        if "--pinned-prefetch" not in rest or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("coalescing requires --pinned-prefetch and single-rank training")
        bs_pos, old_bs = _option_value(rest, "--batch-size")
        ga_pos, old_ga = _option_value(rest, "--grad-accum")
        if old_ga % perf.perf_coalesce:
            raise ValueError("coalescing requires divisible gradient accumulation")
        _set_value(rest, bs_pos, "--batch-size", old_bs * perf.perf_coalesce)
        _set_value(rest, ga_pos, "--grad-accum", old_ga // perf.perf_coalesce)
        _patch_sampler(perf.perf_coalesce)
        print(f"[perf] coalesce={perf.perf_coalesce} batch={old_bs}->{old_bs * perf.perf_coalesce}"
              f" accum={old_ga}->{old_ga // perf.perf_coalesce}; exact source draw order", flush=True)
    torch._dynamo.config.recompile_limit = perf.perf_recompile_limit
    print(f"[perf] dynamo_recompile_limit={perf.perf_recompile_limit}", flush=True)
    sys.argv = [sys.argv[0], *rest]
    try:
        baseline.main()
    finally:
        if _ASYNC is not None:
            _ASYNC.join()


if __name__ == "__main__":
    main()
