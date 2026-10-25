"""Tests for rsp_residual_account_v1: anchors, labels, geometry, arithmetic. No Private captures needed."""
import importlib.util
import pytest

from . import rsp_residual_account_v1 as r

ALLOWED = ("SIM-PIPE", "SIM-TICK-PHYS-CALIBRATED", "PHYS", "HEUR")


@pytest.fixture(scope="module")
def paths():
    return r.kernel_paths()


@pytest.fixture(scope="module")
def report():
    return r.build()


def _predict_pipe():
    return r.load_predict_pipe()


def test_inner_block_reproduces_stopwatch_827(paths):
    assert paths["inner"].cycles == 827


def test_group_loop_blocks_are_extracted_dynamically(paths):
    assert paths["group_pro_cached_last"].cycles < paths["group_pro_cached_mid"].cycles   # last group skips the prefetch
    assert paths["group_pro_streamed_mid"].cycles > paths["group_pro_cached_mid"].cycles  # streamed adds the blocking activation DMA path
    assert paths["cmd_pro_cached"].cycles > paths["cmd_pro_streamed"].cycles               # cached fetches the activation cache too
    assert paths["group_tail_mid"].cycles == 8


def test_helper_paths_agree_with_predict_pipe_within_a_few_clk():
    pp = _predict_pipe()
    prog = r.Program("""
.Lin:
 move s0, s2
 li s4, 0x800
 li t0, 1023
 move t1, zero
 jal DMAInAsync
 nop
.Lend:
.Lout:
 move s0, s2
 li s4, 0x0c0
 li t0, 127
 move t1, zero
 jal DMAOutAsync
 nop
.Lend2:
""")
    got_in = prog.trace("in", ".Lin", ".Lend", {}).cycles
    got_out = prog.trace("out", ".Lout", ".Lend2", {}).cycles
    want_in = pp.cycles(*pp.BLOCKS["prefetch_issue"])[0]
    want_out = pp.cycles(*pp.BLOCKS["output_dma_out_async"])[0]
    assert (want_in, want_out) == (35, 38)
    assert abs(got_in - want_in) <= 3 and abs(got_out - want_out) <= 3


def test_probe_arm_deltas_are_stable_regression_anchors():
    P = {a: r.probe_tile_pipe(a) for a in ("nodma", "pf8", "pf", "pfact", "pfhide", "pfout8")}
    assert P["pf8"] - P["nodma"] == 41 and P["pf"] == P["pf8"]
    assert P["pfact"] - P["pf"] == 33 and P["pfhide"] - P["pf"] == 35
    assert 8 <= P["pfout8"] - P["pf"] <= 9.5


def test_pipe_tracks_the_physical_probe_tile_within_one_percent(report):
    v = report["pipe_vs_phys"]
    assert abs(v["scale_A"] - 1) < 0.01 and abs(v["scale_E"] - 1) < 0.02


def test_remainders_are_tick_term_minus_pipe(report):
    t, rem = report["tick_components"], report["remainders"]
    assert rem["xfer1k"] == pytest.approx(t["xfer1k"])                  # Pipe prices no 1 KiB transfer
    assert rem["issue8"] == pytest.approx(t["issue8"] - 41)
    assert rem["act_blocking"] == pytest.approx(t["act_blocking"] - 33)


@pytest.mark.parametrize("shape,G,chunks,cached", [((512, 512), 8, 16, True), ((128, 512), 8, 4, True), ((1344, 512), 8, 42, True),
                                                   ((512, 1344), 21, 16, False), ((8192, 512), 8, 256, True)])
def test_decoder_shape_geometry(shape, G, chunks, cached, paths):
    p = r.predict_command(*shape, paths, *_rem_heur(), "mid")
    assert (p.G, p.chunks, p.cached, p.tiles) == (G, chunks, cached, G * chunks)


def _rem_heur():
    rem, _, _ = r.remainders()
    return rem, r.Heur()


def test_heur_range_is_ordered_and_streamed_costs_more(paths):
    rem, heur = _rem_heur()
    for shape in ((512, 512), (512, 1344)):
        lo, mid, hi = (r.predict_command(*shape, paths, rem, heur, lvl).clk_per_tile for lvl in ("lo", "mid", "hi"))
        assert lo < mid < hi
    assert r.predict_command(512, 1344, paths, rem, heur, "mid").clk_per_tile > r.predict_command(512, 512, paths, rem, heur, "mid").clk_per_tile


def test_every_block_carries_an_allowed_label(report):
    for row in report["shapes"].values():
        for name, (value, label) in row["blocks_scaled_mid_clk_per_command"].items():
            assert any(label.startswith(a) or a in label for a in ALLOWED), (name, label)
    assert report["cpu_overhead"]["label"].startswith("HEUR")


def test_cpu_overhead_does_not_double_count_command_start(report):
    c = report["cpu_overhead"]
    assert c["clk_per_command"] + c["model_command_start_rsp_clk"] == pytest.approx(c["fitted_intercept_clk"])


def test_explained_share_arithmetic(report):
    f = report["residual_frame"]
    assert f["residual_vs_async"] == pytest.approx(1060.815 - (867.96 + 118.032))
    assert 54 < f["residual_vs_blocking"] < 55.5
    e = report["explained"]["scaled_mid_plus_cpu_overhead vs async composite"]
    assert e["share_of_residual_explained"] == pytest.approx(e["model_minus_composite"] / f["residual_vs_async"], abs=1e-3)
    assert "SUMMARY" in r.explained_summary(report)


def test_conditional_preprocessing_inside_extracted_region_is_refused():
    with pytest.raises(ValueError):
        r.parse_items("#ifdef X\n nop\n#endif\n")


def test_unknown_branch_policy_fails_closed():
    prog = r.Program(".La:\n bnez t0, .Lb\n nop\n.Lb:\n")
    with pytest.raises(KeyError):
        prog.trace("x", ".La", None, {})


def test_command_overhead_fit_reproduces_the_recorded_slope():
    ov = r.fit_command_overhead()
    assert 950 < ov["slope_clk_per_tile_G8"] < 975


def test_per_shape_predicted_residual_is_model_minus_async_composite(report):
    comp = report["residual_frame"]["composite_async_activation"]
    for row in report["shapes"].values():
        assert row["pred_residual_vs_async_composite"] == pytest.approx(row["model_scaled_mid_plus_cpu_overhead"] - comp, abs=0.01)
    assert report["shapes"]["wk"]["pred_residual_vs_async_composite"] > report["shapes"]["wg"]["pred_residual_vs_async_composite"]  # tiny commands amortise the fixed cost worse


@pytest.fixture(scope="module")
def arms():
    return r.arm_predictions()


def test_arm_c_keeps_total_tiles_fixed_and_geometry_legal(arms):
    for key, cached in (("arm_C_cached", True), ("arm_C_streamed", False)):
        for p in arms[key]["points"]:
            assert p["chunks"] * p["G"] == arms[key]["T"] == p["tiles"]
            assert p["rows"] % 32 == 0 and p["cols"] % 64 == 0 and p["cached"] is cached


def test_arm_c_fewer_chunks_cost_less_per_tile_and_hedges_are_ordered(arms):
    pts = arms["arm_C_cached"]["points"]
    per_tile = [p["clk_per_tile"]["mid"] for p in pts]
    assert per_tile == sorted(per_tile, reverse=True)                      # G = 1, 2, 4, 8: more groups per chunk amortise the chunk cost
    c = arms["arm_C_cached"]["apparent_chunk_cost_lo_mid_hi_clk"]
    assert c["lo"] < c["mid"] < c["hi"] and c["mid"] == pytest.approx(arms["arm_C_cached"]["apparent_chunk_cost_clk"], abs=0.11)


def test_arm_c_streamed_minus_cached_is_the_activation_transfer_plus_pipe_path(arms):
    d = arms["arm_C_streamed_minus_cached_per_group_clk"]
    assert 55 < d < 80                                                     # 68.48 PHYS blocking 128 B read, minus/plus Pipe path differences


def test_rival_chunk_cost_from_phys_slope_is_below_the_model_prediction(arms):
    w = arms["chunk_start_wait"]
    assert w["wait_implied_by_phys_slope_clk_per_chunk"] < w["model_mid_clk_per_chunk"]
    assert w["apparent_chunk_cost_if_phys_slope_implied_clk"] < arms["arm_C_cached"]["apparent_chunk_cost_lo_mid_hi_clk"]["lo"]


def test_arm_d_predictions_are_issue_plus_transfer_or_heur_only(arms):
    d, rem, params = arms["arm_D"], *r.remainders()[0::2]
    for k, v in d.items():
        if isinstance(v, dict):
            assert v["lo"] < v["mid"] < v["hi"], k
    assert d["D1_blocking_1KiB_read_delta_vs_nodma"]["mid"] == pytest.approx(params.issue8 + r.transfer_clk(1024, rem["act_blocking"], r.Heur(), "mid"), abs=0.1)
    assert d["D2b_blocking_2D_scale_read_21_rows_exposed"]["mid"] == pytest.approx(21 * r.Heur().row_2d_clk[1])


def test_arm_s_scope_split_adds_up_to_the_stage_figure(arms):
    s = arms["arm_S_scope"]
    assert s["phys_per_command_mix_ffn960_clk_per_tile"] + s["outside_command_clk_per_tile_if_scope"] == pytest.approx(s["stage_clk_per_tile"], abs=0.1)
    assert 975 < s["phys_per_command_mix_ffn960_clk_per_tile"] < 995
