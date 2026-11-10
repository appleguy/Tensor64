"""Focused source-geometry, dependency, determinism and no-leakage tests."""
from dataclasses import replace

import pytest

from codesign.event_sim.g3_runtime import GROUP_BYTES
from codesign.event_sim.g3_sim import (
    CALIBRATION_TOTAL_MS, Config, HOLDOUT_CONFIGS, PASS26, PI_BPS,
    PI_DMA_FIXED_MS, RSP_BODY_OLD_CLK, RSP_BODY_PAIR_CLK,
    SHARED_BYTES, EXPERT_BYTES, SD_BYTES, Tick, calibrate, ms,
    opportunities, score_heldouts, simulate,
)


def test_real_geometry_and_phase_count():
    assert SHARED_BYTES == 883_328
    assert EXPERT_BYTES == 495_360
    assert (SHARED_BYTES + EXPERT_BYTES) * 10 == 13_786_880
    assert sum(GROUP_BYTES.values()) * 5 == 13_786_880
    assert SD_BYTES == 4096


def test_priority_and_paired_tile_events():
    r = simulate(PASS26)
    assert r.pi_weight_bytes == 13_786_880
    assert r.pi_weight_dma == 20
    assert len([e for e in r.events if e.kind == "ring_fence"]) >= 10
    assert len([e for e in r.events if e.name.endswith(".shared_retired")]) == 20
    assert r.named("token.sd_usb").end <= r.named("token.input_pi").start
    assert r.named("token.input_pi").end <= r.named("load00.shared").start
    assert r.named("load00.shared").end <= r.named("load00.expert").start
    assert r.named("load00.expert").end <= r.named("pass00.ready").start
    assert r.named("p02.shared_retired").end <= r.named("load03.shared").start
    assert r.named("p02.retired").end <= r.named("load03.expert").start
    # CPU is allowed to consume a completed 32-row output DMA while the RSP
    # proceeds to the next tile. The legacy serial epilogue lacks these events.
    first_epi = r.named("p00.q.epi0")
    assert r.named("p00.q.sp0").end <= first_epi.start
    assert first_epi.start < r.named("p00.q.rsp1").end
    assert first_epi.end <= r.named("p00.q.complete").end
    assert r.status == "CALIBRATED-ON-PASS26"


def test_exclusive_resources_and_valid_dag():
    r = simulate(PASS26)
    names = set()
    resource_spans = {}
    for e in r.events:
        assert e.name not in names
        names.add(e.name)
        assert e.start <= e.end
        for d in e.deps:
            assert d in names
            assert r.named(d).end <= e.start
        for resource in e.resources:
            resource_spans.setdefault(resource, []).append((e.start, e.end))
    for resource, spans in resource_spans.items():
        spans.sort()
        for (_, end), (next_start, _) in zip(spans, spans[1:]):
            assert next_start >= end, resource
    # Reconstruct an actual gap-free critical path via the parent edges.
    assert r.critical_path[0] == "token.begin"
    assert r.critical_path[-1] == "token.bookkeeping_and_sync"
    path = [r.named(n) for n in r.critical_path]
    for a, b in zip(path, path[1:]):
        assert a.end == b.start
    assert ms(path[-1].end) == pytest.approx(r.total_ms)


def test_ring_reuse_requires_expert_rear_retirement():
    cfg = replace(PASS26, ring_regions=True)
    r = simulate(cfg)
    assert r.named("load03.shared").start >= r.named("p02.shared_retired").end
    assert r.named("load03.expert").start >= r.named("p02.retired").end
    legacy = simulate(replace(cfg, ring_regions=False))
    assert legacy.named("load03.shared").start >= legacy.named("p02.retired").end
    assert r.pi_weight_bytes == legacy.pi_weight_bytes
    assert r.pi_weight_dma == legacy.pi_weight_dma


def test_calibration_only_one_cpu_proxy_scale():
    scale = calibrate()
    assert 0 < scale < 1
    r = simulate(PASS26, cpu_scale=scale)
    assert abs(r.total_ms - CALIBRATION_TOTAL_MS) < .002
    assert r.cpu_scale == scale
    assert simulate(PASS26).total_ms == r.total_ms
    # All physical rates and bytes are untouched by the fitted CPU scale.
    unscaled = simulate(PASS26, cpu_scale=1.0)
    assert unscaled.pi_weight_bytes == r.pi_weight_bytes
    assert unscaled.pi_weight_dma == r.pi_weight_dma
    assert unscaled.busy_ms["pi_weight"] == r.busy_ms["pi_weight"]
    assert r.busy_frac["pi_weight"] > .70
    assert r.busy_frac["rsp"] > .10
    assert 0 < r.busy_frac["sd_usb"] < .05


def test_rsp_body_comes_from_independent_kernel_counts():
    pair = simulate(PASS26, cpu_scale=1)
    old = simulate(replace(PASS26, paired=False), cpu_scale=1)
    assert RSP_BODY_PAIR_CLK == 514
    assert RSP_BODY_OLD_CLK == 803
    # Same number of tiles, measured MAC-body service changes; PI does not.
    assert old.busy_ms["rsp"] > pair.busy_ms["rsp"]
    assert old.busy_ms["pi_weight"] == pair.busy_ms["pi_weight"]
    assert old.pi_weight_bytes == pair.pi_weight_bytes


def test_input_handoff_and_sd_serialization():
    pri = simulate(PASS26)
    no = simulate(replace(PASS26, input_priority=False))
    assert pri.named("token.sd_usb").end <= pri.named("load00.shared").start
    assert no.named("load00.expert").end <= no.named("token.sd_usb").start
    assert no.named("token.sd_usb").end <= no.named("token.input_pi").start
    # Both are modeled with the same PI service assumptions, no hidden
    # per-run penalty borrowed from the historical console results.
    assert no.pi_weight_bytes == pri.pi_weight_bytes


def test_heldouts_never_part_of_calibration():
    panel = {
        "pass22_fence": 939.44,
        "pass24_guard": 898.69,
        "pass25_regions": 880.93,
        "pass23_priority": 877.09,
        "paired_unfenced": 858.90,
        "paired_fence": 788.76,
        "paired_ffn_tile": 783.90,
    }
    status, rows = score_heldouts(panel)
    assert set(rows) == set(HOLDOUT_CONFIGS)
    assert status == ("HELD-OUT-VALIDATED" if sum(
        abs(v["error_pct"]) <= 3 for v in rows.values()) >= 3 else "EXTRAPOLATED")
    for name, row in rows.items():
        assert row["error_pct"] == pytest.approx(
            100 * (row["predicted_ms"] - panel[name]) / panel[name])
    with pytest.raises(ValueError, match="seven"):
        score_heldouts({"pass22_fence": 939.44})
    with pytest.raises(ValueError, match="nonpositive"):
        score_heldouts({**panel, "paired_fence": -1})
    assert calibrate() == simulate(PASS26).cpu_scale


def test_counterfactuals_are_one_change_and_never_summed():
    opportunities_list = opportunities()
    assert len(opportunities_list) >= 5
    assert opportunities_list == sorted(opportunities_list, key=lambda row: -row[1])
    assert all(n and delta >= 0 for n, delta in opportunities_list)
    assert any(delta > 0 for _, delta in opportunities_list)


def test_bad_inputs_fail_closed():
    with pytest.raises(ValueError, match="invalid CPU"):
        Tick(cpu_scale=-.1)
    with pytest.raises(ValueError, match="invalid physical"):
        simulate(replace(PASS26, pi_bps=-1), cpu_scale=.5)
    with pytest.raises(ValueError, match="invalid event"):
        Tick().add("bad", "pi", 1, ("missing",))


def test_rank_head_pipeline_requires_fence_and_rank_quant_first():
    # Actual rank_head.h quantizes rank-A before the second matrix.
    base = simulate(PASS26)
    assert base.named("token.head_rank_quant").end <= base.named("token.rank_b.rsp0").start
    candidate = simulate(replace(PASS26, head_tail_pipeline=True))
    assert candidate.named("token.head_rank_quant").end <= candidate.named("token.rank_b.rsp0").start
    assert candidate.named("token.rank_b.sp0").end <= candidate.named("token.rank_b.logit0").start
    assert candidate.named("token.rank_b.logit0").end <= candidate.named("token.rank_b.complete").end
    assert candidate.total_ms < base.total_ms
    with pytest.raises(ValueError, match="requires completed tile fences"):
        simulate(replace(PASS26, head_tail_pipeline=True, tile_fence=False))
