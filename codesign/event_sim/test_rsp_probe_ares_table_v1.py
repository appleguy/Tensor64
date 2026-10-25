"""Tests for rsp_probe_ares_table_v1: structural counts, layout legality, Ares calibration anchors, band ordering."""
import pytest

from . import rsp_probe_ares_table_v1 as t

ALLOWED = ("STRUCT", "SIM-ARES", "HEUR")


@pytest.fixture(scope="module")
def report():
    return t.build()


def test_layout_matches_kernel_cache_threshold():
    L = t.layout()
    assert L["cached_g_max"] == 8
    assert L["kernel_cached_threshold_lt"] == L["cached_g_max"] + 1     # sltiu a3, t1, 9
    assert L["streamed_g_max"] == 64


def test_round8_matches_sp_dma_length_rule():
    assert [t.round8(n) for n in (4, 8, 12, 36, 84)] == [8, 8, 16, 40, 88]


def test_dma_counts_decoder_wq_shape():
    c = t.dma_counts(512, 512)                       # G = 8, 16 chunks, cached
    assert (c["G"], c["chunks"], c["tiles"], c["cached"]) == (8, 16, 128, True)
    d = c["dma"]
    assert d["weights_1KiB_async"] == {"issues": 128, "bytes": 128 * 1024}
    assert d["scales_2D_async"] == {"issues": 16, "bytes": 16 * 8 * 8}
    assert d["out_128B_async"] == {"issues": 16, "bytes": 16 * 128}
    assert d["sums_blocking"] == {"issues": 1, "bytes": 32} and d["act_cache_blocking"] == {"issues": 1, "bytes": 1024}
    assert c["issues_total"] == 162


@pytest.mark.parametrize("rows,cols", [(8192, 64), (4096, 128), (1024, 512), (3584, 576), (1536, 1344)])
def test_dma_counts_invariants(rows, cols):
    c = t.dma_counts(rows, cols)
    d = c["dma"]
    assert d["weights_1KiB_async"]["bytes"] == c["tiles"] * 1024        # 1 KiB of INT4 weights per 32x64 tile
    assert d["scales_2D_async"]["bytes"] == c["tiles"] * 8              # 8 B of scales per tile
    assert d["out_128B_async"]["bytes"] == rows * 4                     # BE planar signed32 per output row
    assert ("act_stream_128B_blocking" in d) == (not c["cached"])
    if not c["cached"]:
        assert d["act_stream_128B_blocking"]["issues"] == c["tiles"]


def test_bad_geometry_rejected():
    with pytest.raises(ValueError):
        t.dma_counts(100, 512)


def test_ares_dma_rule_holds_on_recorded_ares_data(report):
    chk = report["ares_calibration"]["rule_check"]
    # Blocking 128 B remainder = rule (16 clk) + poll granularity; the 1 KiB prefetch is fully hidden in Ares.
    assert 0 < chk["poll_granularity_clk"] < 4
    assert abs(chk["xfer1k_exposure_clk"]) < 0.1


def test_arm_c_cells_are_inside_the_kernel_contract_and_ordered(report):
    for mode in ("cached", "streamed"):
        pts = report["arm_C"][mode]["points"]
        assert [p["tiles"] for p in pts] == [report["arm_C"][mode]["T"]] * 4
        clks = [p["ares"]["clk"]["mid"] for p in pts]
        assert clks == sorted(clks, reverse=True)            # fewer chunks -> cheaper at fixed tile count
        for p in pts:
            a = p["ares"]
            assert a["clk"]["lo"] <= a["clk"]["mid"] <= a["clk"]["hi"]
            assert a["pipe_floor_clk"] < a["clk"]["lo"]       # DMA waits only add to the instruction path
    assert report["arm_C"]["streamed_minus_cached_per_group_clk"]["mid"] > 0


def test_arm_c_group_cost_anchors_to_recorded_ares_arms(report):
    ares_pf = 910.941       # rsp_dma_hide_probe ares_analysis.json, pf arm (async 1 KiB per tile)
    a = report["arm_C"]["cached"]["fit"]["mid"]["per_group_cost_clk"]
    assert abs(a - ares_pf) / ares_pf < 0.01


def test_arm_d_and_s_present(report):
    d = report["arm_D"]["exposed_clk_vs_nodma_tile"]
    assert d["D2b_blocking_2D_scale_21_rows"]["mid"] == 21.0
    assert d["D1_blocking_1KiB_read"]["mid"] > d["D3_blocking_128B_write"]["mid"]
    s = report["arm_S"]
    assert s["ares_rsp_only_mix_clk_per_tile"]["lo"] <= s["ares_rsp_only_mix_clk_per_tile"]["hi"]
    assert "head" in s["shapes"] and "not_covered" in report
