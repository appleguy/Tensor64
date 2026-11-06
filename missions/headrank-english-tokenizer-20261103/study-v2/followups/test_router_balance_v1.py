#!/usr/bin/env python3
"""Tests for router_balance_v1 (SCO-828). CPU-only, no GPU, toy sizes.

    uv run --offline --no-project --python 3.13 --with numpy --with "torch==2.14.1" \
        --with "filelock<=4.2.6" --with pytest python -B -m pytest -p no:cacheprovider -q test_router_balance_v1.py

Acceptance check: variant 0 reproduces SCO-635's at-init single-expert share (~0.44) and the
flat full-mode drop (~0.276 at n=64 and n=8192, +/-0.02).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import router_balance_v1 as rb  # noqa: E402
import router_capacity_probe_v1 as p  # noqa: E402
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid  # noqa: E402

torch.set_num_threads(2)
V0 = rb.VARIANT_BY_NAME["v0_current"]


def _capture(model, ids, train=True, noisy=True):
    """Top-1 indices of every routed call (read-only capture)."""
    model.train(train)
    model.noise_enabled = noisy
    with p.RouteCapture(model) as cap, torch.no_grad():
        model(ids)
    return cap.calls


# ---------------------------------------------------------------- acceptance

def test_variant0_reproduces_sco635_init_share_and_flat_drop():
    """Acceptance: share ~0.44, drop ~0.276 flat from n=64 to n=8192 (+/-0.02), seeds 0-4, f=2.0, full mode."""
    r = rb.reproduce_sco635()
    for n in ("64", "8192"):
        share, drop = r[n]["share_mean"], r[n]["drop_mean"]
        assert rb.SCO635_SHARE_BAND[0] <= share <= rb.SCO635_SHARE_BAND[1], (n, share)
        assert abs(drop - rb.SCO635_DROP) <= rb.SCO635_DROP_TOL, (n, drop)
    assert abs(r["64"]["drop_mean"] - r["8192"]["drop_mean"]) <= rb.SCO635_DROP_TOL, "drop must stay flat in n"
    # tighter: the SCO-635 report table (HOST, torch 2.1.1) for the same cells
    assert abs(r["64"]["share_mean"] - 0.438) < 0.005 and abs(r["64"]["drop_mean"] - 0.2612) < 0.005
    assert abs(r["8192"]["share_mean"] - 0.441) < 0.005 and abs(r["8192"]["drop_mean"] - 0.2762) < 0.005


def test_wrapper_variant0_is_bit_identical_to_stock_model():
    ids = torch.randint(2, 256, (2, 64), generator=torch.Generator().manual_seed(5))
    torch.manual_seed(3)
    stock = T64CSHybrid(T64CSConfig(capacity_factor=2.0, **p.MOE_SHAPE)).train()
    wrapped = rb.build_variant_model(V0, 3).train()
    sa, sb = stock.state_dict(), wrapped.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    with torch.no_grad():
        la, aa = stock(ids)
        lb, ab = wrapped(ids)
    assert torch.equal(la, lb) and torch.equal(aa, ab)
    assert stock.last_stats["expert_drop_frac"] == wrapped.last_stats["expert_drop_frac"]


# ---------------------------------------------------------------- data

def test_zipf_stream_exponent_marginal_and_prev_token_distribution():
    st = rb.ZipfStream()
    ids = st.sample(256, 512, torch.Generator().manual_seed(11))
    assert int(ids.min()) >= rb.FIRST_ID and int(ids.max()) < rb.VOCAB
    assert abs(rb.fit_zipf_exponent(ids) - rb.ZIPF_EXPONENT) < 0.1
    top = float(st.id_probs().max())
    assert abs(top - 1.0 / sum(1.0 / r for r in range(1, rb.N_RANKS + 1))) < 1e-12
    for part in (ids, ids[:, :-1]):                      # tokens and the prev-token stream
        freq = np.bincount(part.reshape(-1).numpy(), minlength=rb.VOCAB) / part.numel()
        assert abs(freq.max() - top) < 0.006, (freq.max(), top)
    repeat = float((ids[:, 1:] == ids[:, :-1]).float().mean())
    expected = rb.STICK + (1 - rb.STICK) * float((st.id_probs() ** 2).sum())
    assert abs(repeat - expected) < 0.01, (repeat, expected)


def test_analytic_ceilings_for_token_deterministic_routers():
    probs = rb.ZipfStream().id_probs()
    assert abs(probs.sum() - 1.0) < 1e-12
    lpt = rb.lpt_min_max_share(probs)
    assert max(float(probs.max()), 1.0 / rb.E) <= lpt < rb.SHARE_TARGET        # a token table can reach < 0.2
    h = rb.hash_share_distribution(probs, [s * 10007 + r + 1 for s in range(60) for r in range(10)])
    assert h["mean"] > rb.SHARE_TARGET and h["mean"] > lpt                      # a random hash cannot, at s=1.0
    flat = rb.ZipfStream(exponent=0.0).id_probs()
    assert rb.lpt_min_max_share(flat) < 0.11


# ---------------------------------------------------------------- variants

def test_capacity_topk_experts_identical_across_variants():
    ref = rb.build_variant_model(V0, 1)
    ref_experts = {k: v for k, v in ref.state_dict().items() if "experts" in k}
    for v in rb.VARIANTS:
        m = rb.build_variant_model(v, 1)
        assert m.cfg.num_experts == 10 and m.cfg.top_k == 1 and m.cfg.capacity_factor == 2.0
        exp = {k: t for k, t in m.state_dict().items() if "experts" in k}
        assert exp.keys() == ref_experts.keys() and all(torch.equal(exp[k], ref_experts[k]) for k in exp), v.name


def test_zero_init_sends_every_position_to_expert0():
    m = rb.build_variant_model(rb.VARIANT_BY_NAME["v3_zero_init"], 0)
    ids = torch.randint(2, 256, (4, 128), generator=torch.Generator().manual_seed(2))
    res = rb.measure(m, ids)
    n, C = 4 * 128, p.capacity(4 * 128, 2.0)
    assert res["share"] == 1.0
    assert abs(res["drop"] - (n - C) / n) < 1e-6                                # SCO-635 zeroed-router parity


def test_small_std_has_same_top1_as_default_router():
    ids = torch.randint(2, 256, (4, 128), generator=torch.Generator().manual_seed(4))
    for seed in (0, 1, 2):
        a = _capture(rb.build_variant_model(V0, seed), ids)
        b = _capture(rb.build_variant_model(rb.VARIANT_BY_NAME["v3_small_std"], seed), ids)
        same = np.mean([float((x == y).float().mean()) for x, y in zip(a, b)])
        assert same > 0.999, (seed, same)                                       # argmax is scale-invariant


def test_jitter_is_training_only_and_flag_controlled():
    ids = torch.randint(2, 256, (4, 128), generator=torch.Generator().manual_seed(6))
    v1 = rb.VARIANT_BY_NAME["v1_jitter_0p5"]
    base = _capture(rb.build_variant_model(V0, 0), ids)
    clean = _capture(rb.build_variant_model(v1, 0), ids, train=True, noisy=False)
    evalm = _capture(rb.build_variant_model(v1, 0), ids, train=False, noisy=True)
    noisy = _capture(rb.build_variant_model(v1, 0), ids, train=True, noisy=True)
    assert all(torch.equal(x, y) for x, y in zip(base, clean))
    assert all(torch.equal(x, y) for x, y in zip(base, evalm)), "no noise in eval mode"
    changed = np.mean([float((x != y).float().mean()) for x, y in zip(base, noisy)])
    assert 0.0 < changed < 1.0, changed


def test_zloss_variant_scales_only_the_z_term():
    ids = torch.randint(2, 256, (2, 128), generator=torch.Generator().manual_seed(8))
    m0 = rb.build_variant_model(V0, 0)
    m2 = rb.build_variant_model(rb.VARIANT_BY_NAME["v2_zloss_x10"], 0)
    a0 = rb.measure(m0, ids)
    a2 = rb.measure(m2, ids)
    assert a0["share"] == a2["share"] and abs(a0["balance"] - a2["balance"]) < 1e-6
    z0 = a0["z"]                                                                 # stock aux = balance + 0.1 z
    assert abs(a0["aux"] - (a0["balance"] + 0.1 * z0)) < 1e-4
    assert abs(a2["aux"] - a0["aux"] - 0.1 * 9.0 * z0) < 1e-3


def test_hash_router_is_deterministic_prev_token_only_and_has_no_router_grad():
    v4 = rb.VARIANT_BY_NAME["v4_hash_prevtok"]
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(2, 256, (3, 32), generator=g)
    m = rb.build_variant_model(v4, 2)
    calls = _capture(m, ids)
    assert len(calls) == 10
    for r, idx in enumerate(calls):
        prev = torch.cat([torch.full((3, 1), rb.HASH_SENTINEL), ids[:, :-1]], 1).reshape(-1)
        assert torch.equal(idx.reshape(-1), rb.hash_expert(prev, 2 * 10007 + r + 1, 10))
    ids2 = ids.clone()
    ids2[:, 5:] = torch.randint(2, 256, (3, 27), generator=g)
    calls2 = _capture(rb.build_variant_model(v4, 2), ids2)
    assert all(torch.equal(a.view(3, 32)[:, :6], b.view(3, 32)[:, :6]) for a, b in zip(calls, calls2))
    m.train()
    logits, aux = m(ids)
    (logits.float().pow(2).mean() + aux).backward()
    assert all(r.weight.grad is None or float(r.weight.grad.abs().sum()) == 0.0 for r in m.routers)
    m0 = rb.build_variant_model(V0, 2).train()
    logits, aux = m0(ids)
    (logits.float().pow(2).mean() + aux).backward()
    assert float(m0.routers[0].weight.grad.abs().sum()) > 0.0


# ---------------------------------------------------------------- toy optimisation and verdict logic

def test_toy_training_smoke_all_variants():
    st = rb.ZipfStream()
    ev = st.sample(4, 64, torch.Generator().manual_seed(rb.EVAL_SEED))
    for v in rb.VARIANTS:
        r = rb.train_one(v, 0, 3, st, ev, ckpts=(0, 2))
        for ph in ("init", "final"):
            assert r[ph]["reconcile_abs_diff"] < 1e-6
            assert 0.1 <= r[ph]["share"] <= 1.0 and 0.0 <= r[ph]["drop"] <= 1.0
        assert np.isfinite(r["train_nll_last10"]) and set(r["trajectory"]) == {"0", "2"}
        assert (r["init_noisy"] is not None) == (v.jitter > 0)
    summ = rb.summarize([rb.train_one(v, 0, 2, st, ev, ckpts=(0,)) for v in rb.VARIANTS])
    assert summ["v4_hash_prevtok"]["aux_final"] is None and summ["v0_current"]["aux_final"] is not None
    assert "v4_hash_prevtok" in rb.format_table(summ, 2) and "first step" in rb.format_traj_table(summ)


def _fake(share_final_max, first=None, share_final_mean=None):
    m = share_final_max if share_final_mean is None else share_final_mean
    return {"share_final": {"mean": m, "max": share_final_max}, "first_step_below_target_all_seeds": first}


def test_pick_cheapest_orders_by_cost_and_needs_all_seeds():
    names = [v.name for v in rb.VARIANTS]
    s = {n: _fake(0.5) for n in names}
    assert rb.pick_cheapest(s)["cheapest"] is None
    s["v4_hash_prevtok"] = _fake(0.12)
    s["v1_jitter_0p5"] = _fake(0.15)
    assert rb.pick_cheapest(s)["cheapest"] == "v1_jitter_0p5"                    # cost 1 beats cost 2
    s["v3_small_std"] = _fake(0.19)
    assert rb.pick_cheapest(s)["cheapest"] == "v3_small_std"                     # cost 0 beats cost 1
    s["v3_small_std"] = _fake(0.21, share_final_mean=0.19)                       # mean passes, one seed fails
    assert rb.pick_cheapest(s)["cheapest"] == "v1_jitter_0p5"
    s["v0_current"] = _fake(0.1)
    assert rb.pick_cheapest(s)["cheapest"] == "v0_current"                       # declared order breaks the cost tie
    assert rb.first_step_below({"0": 0.5, "2": 0.3, "4": 0.19, "10": 0.1}) == 4
    assert rb.first_step_below({"0": 0.5, "2": 0.3}) is None


def test_init_diagnostics_common_direction_fraction_is_a_fraction():
    ids = rb.ZipfStream().sample(4, 128, torch.Generator().manual_seed(rb.EVAL_SEED))
    d = rb.init_diagnostics((0,), ids)
    for k in ("common_direction_fraction_zipf", "common_direction_fraction_uniform"):
        assert 0.0 < d[k][0] <= 1.0, (k, d[k])
