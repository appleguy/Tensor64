#!/usr/bin/env python3
"""SCO-828 router-balance study v1 (HOST, CPU-only, toy optimisation, no GPU).

Question: which cheap router change removes the concentrated ``prev_token_early``
top-1 routing found by SCO-635 (one expert takes ~44% of assignments at random
init and the full-mode drop stays ~0.276 from n=64 to n=8192 at f=2.0)?

Method: the SAME ``T64CSHybrid`` router / capacity / dispatch code as SCO-635
(``router_capacity_probe_v1`` harness is imported, not copied), wrapped by a
subclass that changes ONLY the routing step.  Experts, top-1 and capacity factor
f=2.0 are identical across variants.  Variants:

  v0_current       router as-is (init std 0.02, existing aux = balance + 0.1 z)
  v1_jitter_*      multiplicative uniform input jitter on the router input,
                   training forwards only (Switch-Transformer style)
  v2_zloss_x10     the router z term inside the model aux scaled x10
                   (the stock aux already carries 0.1 * z)
  v3_zero_init     router weights exactly 0
  v3_small_std     router weights x0.1 (std 0.002; same direction as v0)
  v4_hash_prevtok  deterministic hash of the previous token id, no learned
                   router (balance ceiling)
  v5_aux_*         config-only probes added after the first full run: aux
                   coefficient x10 (with and without the repo-default lr 6e-4)

Toy optimisation: tiny CPU model (d_model 64, 10 experts, top-1, f=2.0),
synthetic Zipfian token stream, next-token CE + aux_coef * aux with the model's
own aux (balance + 0.1 z), <= 300 AdamW steps per variant, 3 seeds.

Evidence classes
----------------
HOST      measured on the Mac Pro CPU with the real model code (every table cell
          that comes from a forward pass or a training run).
ANALYTIC  arithmetic on the exact Zipf probabilities (hash / bin-packing
          ceilings) or the binomial formulas imported from the SCO-635 probe.
No PHYS, no SIM.  This is a toy CPU result, NOT evidence about the trained
Tensor64 model.

Nothing here edits model code, checkpoints or runners.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import router_capacity_probe_v1 as p  # noqa: E402  (SCO-635 harness; also puts the repo root on sys.path)
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid  # noqa: E402

E = p.E
F_CAP = 2.0                      # capacity factor, identical across variants
FIRST_ID = 2                     # ids 0 (BOS-like sentinel) and 1 (PAD) are never emitted
VOCAB = p.MOE_SHAPE["vocab_size"]
N_RANKS = VOCAB - FIRST_ID       # 254 Zipf ranks
ZIPF_EXPONENT = 1.0              # recorded in every output
STICK = 0.3                      # P(repeat previous token); keeps the marginal exactly Zipf
HASH_SENTINEL = 0                # "previous token" of position 0 for the hashed router
_U32 = 0xFFFFFFFF
LR = 2e-3
WARMUP = 10
AUX_COEF = 0.01                  # repo default (train_t64cs.py --aux-coef)
CLIP = 1.0
TRAIN_B, TRAIN_S = 8, 128        # n = 1024 positions, C = 205 per expert at f=2.0
EVAL_B, EVAL_S = 16, 128         # n = 2048 positions, C = 410
EVAL_SEED = 20261105
SHARE_TARGET = 0.2
CKPTS = (0, 2, 4, 10, 25, 50, 100, 150, 200, 250, 300)
# SCO-635 report tolerances (full mode, f=2.0, mean over seeds 0-4).
SCO635_SHARE_BAND = (0.43, 0.46)   # report: 0.438-0.449 per cell, "~44%"
SCO635_DROP = 0.276                # flat 0.2612-0.2762 from n=64 to n=8192
SCO635_DROP_TOL = 0.02


# --------------------------------------------------------------------------
# variants
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Variant:
    name: str
    desc: str
    cost_rank: int            # 0 config/init only, 1 extra training-time op, 2 replaces the learned router
    jitter: float = 0.0       # multiplicative uniform noise half-width on the router input
    z_mult: float = 1.0       # multiplier on the router z term (stock aux uses 0.1 * z)
    init_scale: float = 1.0   # x default router init (std 0.02); 0.0 = exact zero-init
    hashed: bool = False
    aux_coef: float = AUX_COEF
    lr: float = LR


VARIANTS = (
    Variant("v0_current", "router as-is (init std 0.02, stock aux = balance + 0.1 z)", 0),
    Variant("v0_current_lr6e-4", "router as-is, repo-default lr 6e-4 (lr sensitivity of v0)", 0, lr=6e-4),
    Variant("v1_jitter_0p01", "input jitter U(1-0.01, 1+0.01), training only (Switch default)", 1, jitter=0.01),
    Variant("v1_jitter_0p5", "input jitter U(1-0.5, 1+0.5), training only (strong)", 1, jitter=0.5),
    Variant("v2_zloss_x10", "router z term x10 inside aux (0.1 -> 1.0 of the balance weight)", 0, z_mult=10.0),
    Variant("v3_zero_init", "router weights exactly zero at init", 0, init_scale=0.0),
    Variant("v3_small_std", "router weights x0.1 at init (std 0.002, same direction as v0)", 0, init_scale=0.1),
    Variant("v4_hash_prevtok", "hash(prev token id, layer salt) % E, no learned router (ceiling)", 2, hashed=True),
    # Added after the first full run showed that no spec variant gets below 0.2: config-only balance-weight probes.
    Variant("v5_aux_x10", "aux (balance + 0.1 z) coefficient x10 (0.01 -> 0.1)", 0, aux_coef=0.1),
    Variant("v5_aux_x10_lr6e-4", "aux coefficient x10 and repo-default lr 6e-4", 0, aux_coef=0.1, lr=6e-4),
)
VARIANT_BY_NAME = {v.name: v for v in VARIANTS}


def hash_expert(prev: torch.Tensor, salt: int, num_experts: int = E) -> torch.Tensor:
    """Deterministic uint32 avalanche hash of the previous-token id -> expert id (int64 in, int64 out)."""
    x = (prev.long() * 0x9E3779B1 + int(salt) * 0x85EBCA77) & _U32
    x = x ^ (x >> 15)
    x = (x * 0x2C1B3C6D) & _U32
    x = x ^ (x >> 12)
    x = (x * 0x297A2D39) & _U32
    x = x ^ (x >> 15)
    return x % num_experts


class BalanceModel(T64CSHybrid):
    """T64CSHybrid with exactly one change point: the routing step (``_route``) and the router init.

    Variant 0 is bit-identical to the stock model (tested).  Experts, top-1 gate handling,
    capacity (``ceil(f n k / E)``), first-come dispatch and drop counting are the stock code."""

    def __init__(self, cfg: T64CSConfig, variant: Variant, seed: int = 0):
        super().__init__(cfg)
        self.variant = variant
        self.seed = int(seed)
        self.noise_enabled = True            # jitter applies only when training AND this is True
        self._noise_gen = torch.Generator().manual_seed(1_000_003 + self.seed)
        self._ids = None
        if variant.init_scale == 0.0:
            for r in self.routers:
                r.weight.data.zero_()
        elif variant.init_scale != 1.0:
            for r in self.routers:
                r.weight.data.mul_(variant.init_scale)

    def forward(self, input_ids, left_ctx=None, return_head_features=False):
        self._ids = input_ids
        try:
            return super().forward(input_ids, left_ctx, return_head_features)
        finally:
            self._ids = None

    def _hash_route(self, router: int, h: torch.Tensor, collect_stats: bool):
        ids = self._ids
        if ids is None:
            raise RuntimeError("hashed routing needs input_ids (call the model, not a block)")
        b, s = ids.shape
        sent = torch.full((b, 1), HASH_SENTINEL, dtype=ids.dtype, device=ids.device)
        prev = torch.cat([sent, ids[:, :-1]], dim=1).reshape(-1)
        salt = self.seed * 10007 + router + 1
        idx = hash_expert(prev, salt, self.cfg.num_experts).view(-1, 1)
        w = torch.ones(idx.shape, dtype=torch.float32, device=idx.device)
        zero = h.new_zeros((), dtype=torch.float32)
        return idx, w, zero, zero, (w.mean() if collect_stats else None)

    def _route(self, router, h, collect_stats=True, valid=None):
        v = self.variant
        if v.hashed:
            return self._hash_route(router, h, collect_stats)
        if v.jitter > 0.0 and self.training and self.noise_enabled:
            u = torch.rand(h.shape, generator=self._noise_gen, dtype=h.dtype)
            h = h * (1.0 + v.jitter * (2.0 * u - 1.0))
        idx, w, balance, z, ptop = super()._route(router, h, collect_stats=collect_stats, valid=valid)
        if v.z_mult != 1.0:
            z = z * v.z_mult
        return idx, w, balance, z, ptop


def build_variant_model(variant: Variant, seed: int, f: float = F_CAP) -> BalanceModel:
    torch.manual_seed(seed)
    cfg = T64CSConfig(capacity_factor=f, **p.MOE_SHAPE)
    return BalanceModel(cfg, variant, seed)


# --------------------------------------------------------------------------
# synthetic Zipfian token stream
# --------------------------------------------------------------------------

class ZipfStream:
    """i.i.d.-marginal Zipf(exponent) over ids 2..255 with a sticky repeat (P=stick).

    x_t = fresh_{src(t)} where src(t) is the start of the current repeat run, so every position's
    marginal (hence the prev-token distribution) is exactly Zipf(exponent); the repeat gives the
    next-token loss something learnable."""

    def __init__(self, exponent: float = ZIPF_EXPONENT, stick: float = STICK, perm_seed: int = 0):
        ranks = np.arange(1, N_RANKS + 1, dtype=np.float64)
        pr = ranks ** (-exponent)
        self.rank_probs = pr / pr.sum()
        self.exponent = exponent
        self.stick = stick
        rng = np.random.RandomState(perm_seed)
        self.rank_to_id = (FIRST_ID + rng.permutation(N_RANKS)).astype(np.int64)
        self._probs_t = torch.tensor(self.rank_probs, dtype=torch.float64)
        self._r2i_t = torch.tensor(self.rank_to_id)

    def id_probs(self) -> np.ndarray:
        """length-VOCAB vector of exact token probabilities (ids 0, 1 have 0)."""
        out = np.zeros(VOCAB)
        out[self.rank_to_id] = self.rank_probs
        return out

    def sample(self, b: int, s: int, gen: torch.Generator) -> torch.Tensor:
        fresh_rank = torch.multinomial(self._probs_t, b * s, replacement=True, generator=gen).view(b, s)
        keep = torch.rand(b, s, generator=gen) < self.stick
        keep[:, 0] = False
        pos = torch.arange(s).expand(b, s)
        src = torch.cummax(torch.where(keep, torch.zeros_like(pos), pos), dim=1).values
        return self._r2i_t[fresh_rank.gather(1, src)]


def fit_zipf_exponent(ids: torch.Tensor, top: int = 30) -> float:
    """OLS slope of log-frequency vs log-rank over the top ranks (returns the positive exponent)."""
    counts = np.bincount(ids.reshape(-1).numpy(), minlength=VOCAB).astype(np.float64)
    freq = np.sort(counts[FIRST_ID:])[::-1][:top]
    r = np.log(np.arange(1, top + 1))
    slope = np.polyfit(r, np.log(freq / freq.sum()), 1)[0]
    return float(-slope)


# --------------------------------------------------------------------------
# ANALYTIC ceilings for token-deterministic routers
# --------------------------------------------------------------------------

def lpt_min_max_share(probs: np.ndarray, experts: int = E) -> float:
    """Greedy longest-processing-time packing of tokens into experts: a (near-)optimal token table.
    Any token-deterministic router has max share >= max(p_top, 1/E)."""
    loads = np.zeros(experts)
    for pr in np.sort(probs[probs > 0])[::-1]:
        loads[loads.argmin()] += pr
    return float(loads.max())


def hash_share_distribution(probs: np.ndarray, salts, experts: int = E) -> dict:
    """Exact max-expert share of the hash router for each salt under the exact token probabilities."""
    toks = torch.arange(len(probs))
    mx = []
    for salt in salts:
        e = hash_expert(toks, salt, experts).numpy()
        loads = np.bincount(e, weights=probs, minlength=experts)
        mx.append(loads.max())
    mx = np.array(mx)
    return {"mean": float(mx.mean()), "min": float(mx.min()), "max": float(mx.max()),
            "p10": float(np.percentile(mx, 10)), "p90": float(np.percentile(mx, 90)),
            "frac_below_target": float((mx < SHARE_TARGET).mean()), "n_salts": len(mx)}


# --------------------------------------------------------------------------
# measurement (same capture / drop-counting code path as SCO-635)
# --------------------------------------------------------------------------

def measure(model: BalanceModel, ids: torch.Tensor, f: float = F_CAP, noisy: bool = False) -> dict:
    """Train-mode (capacity C = ceil(f n / E)) no_grad forward; per routed call share / drop from captured top-1.

    Jitter is OFF unless ``noisy`` (the deployed router has no noise)."""
    b, s = ids.shape
    n = b * s
    model.cfg.capacity_factor = f
    model.train()
    prev_noise = model.noise_enabled
    model.noise_enabled = bool(noisy)
    try:
        with p.RouteCapture(model) as cap:
            with torch.no_grad():
                _, aux = model(ids)
    finally:
        model.noise_enabled = prev_noise
    if len(cap.calls) != 10:
        raise RuntimeError("expected 10 routed calls, got %d" % len(cap.calls))
    allvalid = np.ones(n, dtype=bool)
    calls = [p.analyze_call(idx, allvalid, n, f, b, s) for idx in cap.calls]
    mean_drop = float(np.mean([c["dropped_fraction"] for c in calls]))
    stats = model.last_stats
    reconcile = abs(mean_drop - stats["expert_drop_frac"])
    if reconcile > 1e-6:
        raise RuntimeError("telemetry reconciliation failed: %.3g" % reconcile)
    shares = [c["max_expert_share"] for c in calls]
    return {
        "n": n,
        "share": float(np.mean(shares)),            # mean over the 10 routed calls
        "share_worst_call": float(np.max(shares)),
        "drop": mean_drop,
        "model_reported_drop": float(stats["expert_drop_frac"]),
        "reconcile_abs_diff": reconcile,
        "balance": float(stats["router_balance"]),
        "z": float(stats["router_z"]),
        "aux": float(aux),
        "adjacent_same_expert": float(np.mean([c["adjacent_same_expert_match"] for c in calls])),
        "per_call_share": shares,
    }


def reproduce_sco635(seeds=p.SEEDS, ns=(64, 8192), f: float = F_CAP) -> dict:
    """Variant 0 through the SCO-635 harness itself (uniform random tokens, full mode)."""
    out = {}
    for n in ns:
        cells = []
        for seed in seeds:
            model = build_variant_model(VARIANT_BY_NAME["v0_current"], seed)
            cells.append(p.run_cell(model, n, f, "full", seed))
        out[str(n)] = {
            "share_mean": float(np.mean([c["max_expert_share_mean"] for c in cells])),
            "drop_mean": float(np.mean([c["model_reported_drop"] for c in cells])),
            "share_per_seed": [c["max_expert_share_mean"] for c in cells],
            "drop_per_seed": [c["model_reported_drop"] for c in cells],
            "seeds": list(seeds),
        }
    return out


# --------------------------------------------------------------------------
# toy optimisation
# --------------------------------------------------------------------------

def train_one(variant: Variant, seed: int, steps: int, stream: ZipfStream, eval_ids: torch.Tensor,
              ckpts=CKPTS, lr: float | None = None) -> dict:
    lr = variant.lr if lr is None else lr
    model = build_variant_model(variant, seed)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed * 7919 + 13)
    traj = {}
    init = measure(model, eval_ids)
    init_noisy = measure(model, eval_ids, noisy=True) if variant.jitter > 0 else None
    traj[0] = {k: init[k] for k in ("share", "drop", "balance", "aux")}
    nll_hist, aux_hist = [], []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / WARMUP)
        x = stream.sample(TRAIN_B, TRAIN_S + 1, gen)
        inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
        model.train()
        logits, aux = model(inp)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss = nll + variant.aux_coef * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        nll_hist.append(float(nll.detach()))
        aux_hist.append(float(aux.detach()))
        if not math.isfinite(nll_hist[-1]) or not math.isfinite(aux_hist[-1]):
            raise RuntimeError("non-finite loss: %s seed %d step %d" % (variant.name, seed, step))
        if step in ckpts:
            m = measure(model, eval_ids)
            traj[step] = {k: m[k] for k in ("share", "drop", "balance", "aux")}
    train_s = time.perf_counter() - t0
    final = measure(model, eval_ids)
    final_noisy = measure(model, eval_ids, noisy=True) if variant.jitter > 0 else None
    return {
        "variant": variant.name, "seed": seed, "steps": steps,
        "init": init, "init_noisy": init_noisy, "final": final, "final_noisy": final_noisy,
        "trajectory": {str(k): v for k, v in traj.items()},
        "train_nll_first10": float(np.mean(nll_hist[:10])), "train_nll_last10": float(np.mean(nll_hist[-10:])),
        "train_aux_first10": float(np.mean(aux_hist[:10])), "train_aux_last10": float(np.mean(aux_hist[-10:])),
        "train_wall_s": round(train_s, 2),
    }


def _agg(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
            "half_range": float((a.max() - a.min()) / 2.0), "per_seed": [float(v) for v in a]}


def first_step_below(traj: dict, target: float = SHARE_TARGET):
    """Smallest checkpoint step at which the share is below target (None if never)."""
    for k in sorted(traj, key=int):
        if traj[k] < target:
            return int(k)
    return None


def summarize(runs: list) -> dict:
    """Per variant: init/final share, drop, aux, balance aggregated over seeds."""
    by = {}
    for r in runs:
        by.setdefault(r["variant"], []).append(r)
    out = {}
    for name, rs in by.items():
        hashed = VARIANT_BY_NAME[name].hashed
        d = {"seeds": [r["seed"] for r in rs]}
        for phase in ("init", "final"):
            d["share_" + phase] = _agg([r[phase]["share"] for r in rs])
            d["share_worst_call_" + phase] = _agg([r[phase]["share_worst_call"] for r in rs])
            d["drop_" + phase] = _agg([r[phase]["drop"] for r in rs])
            d["balance_" + phase] = None if hashed else _agg([r[phase]["balance"] for r in rs])
            d["aux_" + phase] = None if hashed else _agg([r[phase]["aux"] for r in rs])
            d["z_" + phase] = None if hashed else _agg([r[phase]["z"] for r in rs])
        if rs[0]["final_noisy"] is not None:
            d["share_init_noisy"] = _agg([r["init_noisy"]["share"] for r in rs])
            d["share_final_noisy"] = _agg([r["final_noisy"]["share"] for r in rs])
            d["drop_final_noisy"] = _agg([r["final_noisy"]["drop"] for r in rs])
        d["train_nll_first10"] = _agg([r["train_nll_first10"] for r in rs])
        d["train_nll_last10"] = _agg([r["train_nll_last10"] for r in rs])
        d["train_wall_s"] = _agg([r["train_wall_s"] for r in rs])
        d["traj_share_mean"] = {k: float(np.mean([r["trajectory"][k]["share"] for r in rs]))
                                for k in rs[0]["trajectory"]}
        d["traj_share_max"] = {k: float(np.max([r["trajectory"][k]["share"] for r in rs]))
                               for k in rs[0]["trajectory"]}
        d["traj_drop_mean"] = {k: float(np.mean([r["trajectory"][k]["drop"] for r in rs]))
                               for k in rs[0]["trajectory"]}
        d["first_step_below_target_all_seeds"] = first_step_below(d["traj_share_max"])
        out[name] = d
    return out


def pick_cheapest(summary: dict, target: float = SHARE_TARGET) -> dict:
    """Cheapest passing variant: lowest cost_rank, then declared order.  A variant passes when the
    max-expert share after training is below ``target`` for EVERY seed (upper end of the range)."""
    order = {v.name: i for i, v in enumerate(VARIANTS)}
    rows = []
    for name, d in summary.items():
        v = VARIANT_BY_NAME[name]
        rows.append({"variant": name, "cost_rank": v.cost_rank,
                     "share_final_mean": d["share_final"]["mean"],
                     "share_final_max_seed": d["share_final"]["max"],
                     "passes_mean": d["share_final"]["mean"] < target,
                     "passes_all_seeds": d["share_final"]["max"] < target,
                     "first_step_below_target_all_seeds": d["first_step_below_target_all_seeds"]})
    passing = sorted((r for r in rows if r["passes_all_seeds"]),
                     key=lambda r: (r["cost_rank"], order.get(r["variant"], 99)))
    return {"target": target, "rows": rows, "cheapest": passing[0]["variant"] if passing else None,
            "all_passing": [r["variant"] for r in passing]}


# --------------------------------------------------------------------------
# diagnostics (HOST) and init sweep over the Zipf exponent
# --------------------------------------------------------------------------

def router_input_common_fraction(model: BalanceModel, ids: torch.Tensor) -> float:
    """HOST: mean over routed calls of ||mean_t h_t||^2 / mean_t ||h_t||^2 for the router input h.
    1.0 = every position feeds the router the same vector (pure common direction)."""
    fr = []
    orig = model._route

    def spy(router, h, collect_stats=True, valid=None):
        hh = h.detach().float()
        fr.append(float(hh.mean(0).pow(2).sum() / hh.pow(2).sum(-1).mean()))
        return orig(router, h, collect_stats=collect_stats, valid=valid)

    model.train()
    model._route = spy
    try:
        with torch.no_grad():
            model(ids)
    finally:
        del model._route
    return float(np.mean(fr))


def init_diagnostics(seeds, eval_ids: torch.Tensor) -> dict:
    out = {"common_direction_fraction_zipf": [], "common_direction_fraction_uniform": []}
    uni, _ = p.make_input(2048, "full", 0)
    for seed in seeds:
        m = build_variant_model(VARIANT_BY_NAME["v0_current"], seed)
        out["common_direction_fraction_zipf"].append(router_input_common_fraction(m, eval_ids))
        out["common_direction_fraction_uniform"].append(router_input_common_fraction(m, uni))
    return out


def init_exponent_sweep(exponents=(0.0, 0.8, 1.0, 1.2, 1.5), seeds=(0, 1, 2)) -> dict:
    """HOST + ANALYTIC at init (no training): v0 vs hashed router, share/drop vs the Zipf exponent."""
    res = {}
    for ex in exponents:
        st = ZipfStream(exponent=ex)
        ids = st.sample(EVAL_B, EVAL_S, torch.Generator().manual_seed(EVAL_SEED))
        row = {"top_token_prob": float(st.id_probs().max()),
               "lpt_table_min_max_share": lpt_min_max_share(st.id_probs()),
               "hash_analytic": hash_share_distribution(st.id_probs(), [s * 10007 + r + 1 for s in range(50)
                                                                         for r in range(10)])}
        for name in ("v0_current", "v4_hash_prevtok"):
            ms = [measure(build_variant_model(VARIANT_BY_NAME[name], sd), ids) for sd in seeds]
            row[name] = {"share": _agg([m["share"] for m in ms]), "drop": _agg([m["drop"] for m in ms])}
        res[str(ex)] = row
    return res


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def _pm(a, nd=3):
    return "%.*f +/- %.*f" % (nd, a["mean"], nd, a["half_range"])


def format_table(summary: dict, steps: int = 300) -> str:
    lines = ["| variant | share init | share @%d | drop init | drop @%d | aux init | aux @%d | balance @%d | cost |"
             % (steps, steps, steps, steps),
             "|---|---|---|---|---|---|---|---|---:|"]
    for v in VARIANTS:
        if v.name not in summary:
            continue
        d = summary[v.name]
        aux_i = "n/a" if d["aux_init"] is None else _pm(d["aux_init"])
        aux_f = "n/a" if d["aux_final"] is None else _pm(d["aux_final"])
        bal_f = "n/a" if d["balance_final"] is None else _pm(d["balance_final"])
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %d |" % (
            v.name, _pm(d["share_init"]), _pm(d["share_final"]), _pm(d["drop_init"]), _pm(d["drop_final"]),
            aux_i, aux_f, bal_f, v.cost_rank))
    lines.append("")
    lines.append("Cells are mean +/- half-range over seeds (HOST). share = max-expert share of top-1 "
                 "assignments, mean over the 10 routed calls.")
    return "\n".join(lines)


def format_traj_table(summary: dict) -> str:
    steps = sorted({int(k) for d in summary.values() for k in d["traj_share_mean"]})
    lines = ["| variant | " + " | ".join("s%d" % k for k in steps) + " | first step <%.1f (all seeds) |" % SHARE_TARGET,
             "|---|" + "---|" * len(steps) + "---|"]
    for v in VARIANTS:
        if v.name not in summary:
            continue
        d = summary[v.name]
        fs = d["first_step_below_target_all_seeds"]
        lines.append("| %s | %s | %s |" % (v.name, " | ".join("%.3f" % d["traj_share_mean"][str(k)] for k in steps),
                                           "never" if fs is None else str(fs)))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def _worker(task):
    """Process-pool entry: one (variant, seed) toy run; deterministic given the arguments."""
    name, seed, steps, ckpts = task
    torch.set_num_threads(1)
    stream = ZipfStream()
    eval_ids = stream.sample(EVAL_B, EVAL_S, torch.Generator().manual_seed(EVAL_SEED))
    return train_one(VARIANT_BY_NAME[name], seed, steps, stream, eval_ids, ckpts)


def _run_line(r, wall):
    return "RUN " + json.dumps({"variant": r["variant"], "seed": r["seed"],
                                "share": [round(r["init"]["share"], 4), round(r["final"]["share"], 4)],
                                "drop": [round(r["init"]["drop"], 4), round(r["final"]["drop"], 4)],
                                "aux": [round(r["init"]["aux"], 4), round(r["final"]["aux"], 4)],
                                "train_s": r["train_wall_s"], "elapsed_s": round(wall, 1)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6, help="parallel (variant, seed) runs, 1 torch thread each")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=[v.name for v in VARIANTS])
    ap.add_argument("--budget-s", type=float, default=1200.0, help="hard cap on toy-optimisation elapsed wall time")
    ap.add_argument("--quick", action="store_true", help="2 variants, 1 seed, 20 steps (smoke)")
    args = ap.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise SystemExit("create-only output exists: " + str(args.out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(mode=0o700)
    torch.set_num_threads(1)
    names = ["v0_current", "v4_hash_prevtok"] if args.quick else args.variants
    seeds = [0] if args.quick else args.seeds
    steps = 20 if args.quick else args.steps
    if len(seeds) > 3 or steps > 300:
        raise SystemExit("spec limit: <= 3 seeds and <= 300 steps per variant")
    ckpts = tuple(c for c in CKPTS if c <= steps)

    stream = ZipfStream()
    eval_ids = stream.sample(EVAL_B, EVAL_S, torch.Generator().manual_seed(EVAL_SEED))
    probs = stream.id_probs()
    fitted = fit_zipf_exponent(stream.sample(256, 512, torch.Generator().manual_seed(7)))

    started = time.monotonic()
    repro = reproduce_sco635()
    print("REPRO", json.dumps({n: (round(v["share_mean"], 4), round(v["drop_mean"], 4)) for n, v in repro.items()}),
          flush=True)
    diag = init_diagnostics(seeds, eval_ids)
    sweep = init_exponent_sweep()

    tasks = [(name, seed, steps, ckpts) for name in names for seed in seeds]
    t_toy = time.monotonic()
    results = {}
    if args.workers <= 1:
        for t in tasks:
            results[(t[0], t[1])] = r = _worker(t)
            print(_run_line(r, time.monotonic() - t_toy), flush=True)
    else:
        import concurrent.futures as cf
        import multiprocessing as mp
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(_worker, t): t for t in tasks}
            for fut in cf.as_completed(futs):
                t = futs[fut]
                results[(t[0], t[1])] = r = fut.result()
                print(_run_line(r, time.monotonic() - t_toy), flush=True)
    toy_elapsed = time.monotonic() - t_toy
    runs = [results[(t[0], t[1])] for t in tasks]
    toy_serial_sum = sum(r["train_wall_s"] for r in runs)
    if toy_elapsed > args.budget_s:
        raise RuntimeError("toy-optimisation elapsed %.0f s exceeded the %.0f s budget" % (toy_elapsed, args.budget_s))

    summary = summarize(runs)
    verdict = pick_cheapest(summary)
    salts = [sd * 10007 + r + 1 for sd in range(200) for r in range(10)]
    doc = {
        "schema": "sco828-router-balance-v1",
        "evidence": "HOST (forward passes and toy training on CPU) + ANALYTIC (ceilings)",
        "device": "cpu", "workers": args.workers, "threads_per_worker": 1, "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "toy_task": {"zipf_exponent": ZIPF_EXPONENT, "fitted_exponent_top30": fitted, "stick": STICK,
                     "ranks": N_RANKS, "vocab": VOCAB, "top_token_prob": float(probs.max()),
                     "train_batch": [TRAIN_B, TRAIN_S], "eval_batch": [EVAL_B, EVAL_S],
                     "lr_default": LR, "warmup": WARMUP, "aux_coef": AUX_COEF, "clip": CLIP,
                     "optimizer": "AdamW(betas 0.9/0.95, wd 0)", "steps": steps, "seeds": seeds,
                     "capacity_factor": F_CAP, "experts": E, "top_k": 1, "d_model": p.MOE_SHAPE["d_model"],
                     "eval_seed": EVAL_SEED, "checkpoints": list(ckpts)},
        "variants": [asdict(v) for v in VARIANTS if v.name in names],
        "sco635_reproduction_variant0": repro,
        "init_diagnostics": diag,
        "init_exponent_sweep": sweep,
        "analytic": {
            "top_token_prob": float(probs.max()),
            "lpt_table_min_max_share": lpt_min_max_share(probs),
            "hash_max_share_over_salts": hash_share_distribution(probs, salts),
            "uniform_max_share": 1.0 / E,
        },
        "runs": runs, "summary": summary, "verdict": verdict,
        "toy_optimisation_elapsed_wall_s": round(toy_elapsed, 2),
        "toy_optimisation_serial_sum_s": round(toy_serial_sum, 2),
        "total_wall_s": round(time.monotonic() - started, 2),
        "not_evidence_about_trained_tensor64": True, "physical_n64": False,
    }
    with (args.out / "results_v1.json").open("x") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    with (args.out / "table_v1.md").open("x") as fh:
        fh.write(format_table(summary, steps) + "\n\n" + format_traj_table(summary) + "\n")
    print(format_table(summary, steps))
    print(format_traj_table(summary))
    print("VERDICT", json.dumps({"cheapest": verdict["cheapest"], "all_passing": verdict["all_passing"]}))
    print("DONE", args.out, "toy_elapsed_s", doc["toy_optimisation_elapsed_wall_s"],
          "toy_serial_sum_s", doc["toy_optimisation_serial_sum_s"], "total_s", doc["total_wall_s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
