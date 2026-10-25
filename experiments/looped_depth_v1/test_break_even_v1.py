import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import break_even_v1 as b  # noqa: E402

RESULT = Path(__file__).resolve().parent / "break_even_v1_RESULT.json"


def test_recorded_result_reproduces():
    assert b.run() == json.loads(RESULT.read_text())


def test_report_table_values():
    rows = {r["R"]: r for r in b.table()}
    assert [rows[r]["C_ms"] for r in (1, 2, 3, 4)] == [50.0, 99.9, 149.9, 199.9]
    assert [rows[r]["I_unshared_ms"] for r in (1, 2, 3, 4)] == [154.9, 309.8, 464.7, 619.6]
    assert all(rows[r]["I_loop_ms"] == 154.9 for r in rows)
    assert (rows[2]["saving_pinned_ms"], rows[2]["saving_streamed_once_ms"]) == (209.9, 154.9)
    assert (rows[3]["saving_pinned_ms"], rows[3]["saving_streamed_once_ms"]) == (314.8, 309.8)


def test_ledgers_match_report_and_manifest():
    g = b.ledgers()
    assert g["block_weights"] == 3_014_656 and g["block_int4_codes_B"] == 1_507_328
    assert g["manifest_remainder_over_five_blocks"] == 8_192      # norms and other small tensors, not itemised here
    assert g["kv_4_virtual_layers_ctx256_B"] == 262_144 and g["kv_6_virtual_layers_ctx256_B"] == 393_216
    assert (g["head_full_params"], g["head_rank128_params"]) == (8_388_608, 2_162_688)
    assert g["experts48_weights"] == 47_185_920 and g["experts48_codes_B"] == 23_592_960
    assert (g["top2_pi_ms"], g["top2_rsp_ms"]) == (50.5, 16.3)
    assert g["router_coeffs"] == 24_576 and g["adapter_rank8_params"] == 8_192
    assert 461.0 < g["useful_bytes_hybrid_MB"] < 462.0              # the report says "approximately 462 MB"


def test_report_ratio_agrees_with_repo_tile_geometry_and_g5l2_csv():
    t = b.tile_consistency()
    assert t["tile_bytes"] == 1032
    assert abs(t["pi_over_rsp_one_pass_tile"] / t["pi_over_rsp_one_pass_report"] - 1) < 0.01
    assert abs(t["pi_over_rsp_two_pass_tile"] / t["g5l2_csv_pi_over_rsp"] - 1) < 0.05
    assert abs(t["g5l2_pi_ms_at_B"] / t["g5l2_csv_pi_busy_ms"] - 1) < 0.01


def test_repo_pack_geometry_gives_1032_bytes_per_tile():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from codesign.event_sim import weight_check_price_v1 as w
    g = w.geometry()
    assert (g["codes_bytes"] + g["scales_bytes"]) // g["tiles"] == b.TILE_CODE_BYTES + b.TILE_SCALE_BYTES
    assert (g["codes_bytes"] + g["scales_bytes"]) % g["tiles"] == 0


def test_sol5_decoder_is_a_resident_looped_core_with_first_loop_kv():
    s = b.sol5_anchor()
    assert s["core_params"] == 6_684_672
    assert s["macs_kv_first_loop_only"] == s["recorded_body_macs"] == 25_559_040
    assert s["macs_all_loops_independent_kv"] - s["macs_kv_first_loop_only"] == 1_179_648
    assert 2.0 < s["wall_over_body_floor"] < 2.15 and s["rsp_call_plus_cpu_ms"] < s["phys_wall_ms"] + 1
