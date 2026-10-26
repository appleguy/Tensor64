from codesign.event_sim.cache_sim import (
    DirectMappedCache,
    ffn_layout,
    simulate_ffn_alignment_sweep,
    simulate_ffn_stages,
)


def test_vr4300_dcache_uses_16_byte_lines_and_8k_aliases():
    cache = DirectMappedCache()
    base = 0x80000000
    assert cache.index(base) == cache.index(base + 8192)
    assert cache.index(base) != cache.index(base + 16)


def test_dirty_conflict_counts_fill_and_writeback_separately():
    cache = DirectMappedCache()
    base = 0x80000000
    first = cache.access(base, write=True)
    second = cache.access(base + 8192, write=False)

    assert (first.line_fills, first.clean_misses, first.dirty_evictions) == (1, 1, 0)
    assert (second.line_fills, second.clean_misses, second.dirty_evictions) == (1, 0, 1)


def test_hit_writeback_cleans_a_resident_line_without_allocating_a_miss():
    cache = DirectMappedCache()
    base = 0x80000000
    cache.access(base, write=True)

    assert cache.writeback(base, 16) == 1
    assert cache.writeback(base, 16) == 0
    conflict = cache.access(base + 8192, write=False)
    assert (conflict.clean_misses, conflict.dirty_evictions) == (1, 0)


def test_ffn_layout_matches_e_state_member_order_and_set_aliases():
    layout = ffn_layout(1024)

    assert layout["gate"].start == 11264
    assert layout["up"].start == 15360
    assert layout["ff"].start == 19456
    assert layout["q6"].start == 58368
    assert layout["quant_act"].start == 100416
    assert layout["gate"].size == 4096
    assert layout["ff"].size == 4096


def test_stage_simulation_reports_named_buffer_events_at_all_measured_widths():
    expected_widths = (960, 1152, 1344)
    expected_stages = {
        "gemv_gate",
        "epilogue_gate",
        "gemv_up",
        "epilogue_up",
        "activation",
        "norm_ffn",
        "quantize_down",
        "gemv_down",
        "epilogue_down",
        "residual_add",
    }

    for width in expected_widths:
        result = simulate_ffn_stages(width)
        assert set(result["stages"]) == expected_stages
        assert result["width"] == width
        for stage in result["stages"].values():
            assert stage["clean_misses"] >= 0
            assert stage["dirty_evictions"] >= 0
            assert stage["explicit_writeback_lines"] >= 0
        assert result["stages"]["activation"]["by_buffer"]["gate"]["line_fills"] >= 0
        assert result["stages"]["gemv_gate"]["by_buffer"]["raw_output"]["line_fills"] > 0


def test_alignment_sweep_bounds_unknown_raw_buffer_color_without_timing_claims():
    result = simulate_ffn_alignment_sweep(1024)

    assert result["raw_color_scenarios"] == 128
    assert result["raw_buffer_alignment_bytes"] == 64
    assert result["state_base_mod64"] == 32
    assert result["raw_color_phase_relative_to_state"] == 32
    assert result["raw_color_stride_bytes"] == 64
    assert result["stage_ranges"]["gemv_gate"]["line_fills"]["min"] > 0
    assert result["stage_ranges"]["gemv_gate"]["line_fills"]["mean"] >= result["stage_ranges"]["gemv_gate"]["line_fills"]["min"]
    assert result["set_overlap_ranges_by_raw_color"]["gate:ff"]["max"] > 0
    assert any("not physical" in item for item in result["limits"])


def test_alignment_sweep_follows_state_symbol_low_six_bits():
    zero_phase = simulate_ffn_alignment_sweep(960, state_base_mod64=0)
    sixteen_phase = simulate_ffn_alignment_sweep(960, state_base_mod64=16)
    assert zero_phase["raw_color_phase_relative_to_state"] == 0
    assert sixteen_phase["raw_color_phase_relative_to_state"] == 48


def test_ffn_state_gap_probe_changes_4k_cache_color_but_8k_preserves_it():
    base_layout = ffn_layout(960)
    gap4_layout = ffn_layout(960, state_gap_after_gate_bytes=4096)
    gap8_layout = ffn_layout(960, state_gap_after_gate_bytes=8192)

    assert gap4_layout["gate"] == base_layout["gate"]
    assert gap4_layout["up"].start == base_layout["up"].start + 4096
    assert gap4_layout["ff"].start == base_layout["ff"].start + 4096
    assert gap4_layout["q6"].start == base_layout["q6"].start + 4096
    assert gap4_layout["quant_act"].start == base_layout["quant_act"].start + 4096
    assert gap8_layout["up"].start == base_layout["up"].start + 8192

    base = simulate_ffn_stages(960)
    gap4 = simulate_ffn_stages(960, state_gap_after_gate_bytes=4096)
    gap8 = simulate_ffn_stages(960, state_gap_after_gate_bytes=8192)

    assert base["set_overlaps"]["gate:up"] == 0
    assert gap4["set_overlaps"]["gate:up"] == 224
    assert gap8["set_overlaps"] == base["set_overlaps"]
    assert gap8["stages"] == base["stages"]
    assert gap4["stages"] != base["stages"]
    assert gap4["state_gap_after_gate_bytes"] == 4096
    assert gap8["state_gap_after_gate_bytes"] == 8192
