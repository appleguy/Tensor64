"""ANALYTIC geometry arithmetic tests (no model, no hardware)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geometry_matched_compute as gm


def test_d_split_matches_report():
    p = gm.block_params(512, 2, 1344)
    assert (p["qo"], p["kv"], p["ffn"]) == (524_288, 131_072, 2_064_384)
    assert gm.active_macs(gm.GEOMETRIES["D"], False) == gm.REPORT_TARGET == 54_394_880 + 5_242_880 + 4_194_304


def test_report_basis_within_stated_band():
    for k, g in gm.GEOMETRIES.items():
        dev = (gm.active_macs(g, False) - gm.REPORT_TARGET) / gm.REPORT_TARGET * 100
        assert abs(dev) <= 0.83 + 1e-9, (k, dev)
    assert round(gm.active_macs(gm.GEOMETRIES["A"], False) / 1e6, 3) == 63.308
    assert gm.kv_cache_kib(gm.GEOMETRIES["D"], False) == 1280 and gm.kv_cache_kib(gm.GEOMETRIES["A"], False) == 1408


def test_shared_kv_basis_production_semantics():
    # Wk/Wv only in the first loop: D saves 10 * 131,072 MACs, KV cache per unique block
    assert gm.active_macs(gm.GEOMETRIES["D"], False) - gm.active_macs(gm.GEOMETRIES["D"], True) == 1_310_720
    assert gm.kv_cache_kib(gm.GEOMETRIES["D"], True) == 640 and gm.kv_cache_kib(gm.GEOMETRIES["A"], True) == 704
    t = gm.table(True)
    assert abs(t["C"]["dev_vs_D_pct"] - 2.10) < 0.01 and abs(t["A"]["dev_vs_D_pct"] + 1.05) < 0.01
    assert t["C"]["kv_kib"] == 1280  # no recurrence: nothing to share


def test_unique_trunk_params_pinned():
    assert gm.unique_trunk_params(gm.GEOMETRIES["D"]) == 27_197_440
    assert gm.unique_trunk_params(gm.GEOMETRIES["C"]) == 54_394_880
