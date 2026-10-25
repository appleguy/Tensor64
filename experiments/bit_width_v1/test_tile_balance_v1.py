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


def test_int3_gives_no_speedup_at_fast_pi():
    for key, row in t.balance().items():
        if key.startswith("fast_19.46"):
            for extra in t.EXTRA_INT3:
                assert row[f"int3_extra_{extra}"]["ratio_vs_int4"] >= 0.998


def test_tile_pi_time_matches_rsp_body_at_fast_pi():
    row = t.balance()["fast_19.46|pipe_hot_body_827"]
    assert abs(row["pi_clocks_int4"] - 827) < 3
