import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tile_balance_v1 as t  # noqa: E402

RESULT = Path(__file__).resolve().parent / "tile_balance_v1_RESULT.json"


def test_recorded_result_reproduces():
    assert t.run() == json.loads(RESULT.read_text())


def test_decode_is_384_per_tile_not_96():
    m = t.tile_mix()
    assert m["decode_per_block"] == 96 and m["iterations_per_tile"] == 4
    assert m["decode_per_tile"] == 384 and m["dot_per_tile"] == 260


def test_int4_tile_vu_issue_dominates_pipe_body():
    m = t.tile_mix()
    assert 0.85 < m["vu_ops_per_tile_over_pipe_827"] < 0.95
    assert 0.5 < m["decode_share_of_vu_ops"] < 0.55


def test_tile_bytes_are_the_repo_2048_mac_tile_not_a_quarter_tile():
    # CORRECTED 2026-10-25 (thread 17): 258 / 194 B was one 512-weight quarter-tile
    assert t.TILE_BYTES == {"INT4": 4 * 258, "INT3": 4 * 194} == {"INT4": 1032, "INT3": 776}
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from codesign.event_sim import weight_check_price_v1 as w
    g = w.geometry()
    assert (g["codes_bytes"] + g["scales_bytes"]) / g["tiles"] == t.TILE_BYTES["INT4"]


def test_int4_tile_is_pi_bound_at_both_pi_settings_and_one_or_two_passes():
    for key, row in t.balance().items():
        assert row["int4_tile_clocks"] == row["pi_clocks_int4"], key
    assert abs(t.balance()["fast_19.46|sol5_stage_1060.82|x1"]["pi_clocks_int4"] - 3314.5) < 0.1


def test_int3_shortens_the_streamed_tile_by_about_a_quarter_even_with_extra_decode():
    for key, row in t.balance().items():
        for extra in t.EXTRA_INT3:
            ratio = row[f"int3_extra_{extra}"]["ratio_vs_int4"]
            assert 0.75 <= ratio <= 0.80, (key, extra)
