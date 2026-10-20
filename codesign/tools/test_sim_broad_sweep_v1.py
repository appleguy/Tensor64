import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capacity_candidates_v1 as cc  # noqa: E402
import sim_broad_sweep_v1 as sw  # noqa: E402

V3 = json.loads((sw.V3_DIR / "predictions.json").read_text())
CAL, SFIT = V3["calibration_snapshot"], V3["stream_fit_snapshot"]


def test_v3_candidates_reproduce_v3_predictions_exactly():
    cands = json.loads((sw.V3_DIR / "candidates.json").read_text())["candidates"]
    by_id = {r["id"]: r for r in V3["results"]}
    for i, c in enumerate(cands):
        got = sw.evaluate(sw.normalize_candidate(c, i), CAL, SFIT)
        want = by_id[c["id"]]
        assert got["compute"]["ms_per_token"] == want["compute"]["ms_per_token"], c["id"]
        assert got["compute"]["lo80_ms"] == want["compute"]["lo80_ms"], c["id"]
        assert got["compute"]["hi80_ms"] == want["compute"]["hi80_ms"], c["id"]
        assert got["parameters"] == want["parameters"], c["id"]
        assert got["memory"] == want["memory"], c["id"]
        assert got["in_sample_correction"] == want["in_sample_correction"], c["id"]


def test_fast_frontier_matches_generator_pareto_and_int4_filter():
    rows = [sw.compact(r, "v3") for r in V3["results"]]
    for ms in (667, 1000):
        for stretch in (False, True):
            slow = {r["id"] for r in cc.pareto(V3["results"], ms, stretch)}
            assert {r["id"] for r in sw.frontier_fast(rows, ms, stretch)} == slow
            slow4 = {r["id"] for r in cc.pareto_int4(V3["results"], ms, stretch)}
            assert {r["id"] for r in sw.frontier_fast([r for r in rows if sw.int4_eligible(r)], ms, stretch)} == slow4


def test_sampler_is_seeded_valid_and_counts_rejections():
    a = sw.sweep(150, 7, CAL, SFIT, batch=300, max_batches=10)
    b = sw.sweep(150, 7, CAL, SFIT, batch=300, max_batches=10)
    assert [r["id"] for r in a["rows"]] == [r["id"] for r in b["rows"]]
    assert [r["compute"]["ms_per_token"] for r in a["rows"]] == [r["compute"]["ms_per_token"] for r in b["rows"]]
    assert len(a["rows"]) >= 150
    assert len({r["id"] for r in a["rows"]}) == len(a["rows"])
    for r in a["rows"]:
        cfg = r["config"]
        assert r["memory"]["stretch_feasible"]
        assert cfg["d_model"] % cfg["n_heads"] == 0 and cfg["n_heads"] % cfg["n_kv_heads"] == 0
        assert "head_dim_request" not in cfg
        if cfg.get("loops_per_group") is not None:
            assert len(cfg["loops_per_group"]) == cfg["n_groups"]
            assert max(cfg["loops_per_group"]) <= cfg["loops"]
        if r["extensions"].get("engram_storage") == "sd":
            assert cfg["engram_v2"]
    assert sum(a["rejected_before_eval"].values()) + sum(a["rejected_after_eval"].values()) \
        + sum(a["eval_errors"].values()) + len(a["rows"]) == a["attempted"]
    structures = {r["family"] for r in a["rows"]}
    assert len(structures) >= 4


def test_validate_rejects_bad_gqa_and_group_loops():
    cand = sw.sample_candidate("dense", [0.5] * sw.NDIM, 1)
    cand["config"]["n_kv_heads"] = cand["config"]["n_heads"] + 1
    assert sw.validate(cand) is not None
    cand = sw.sample_candidate("pingpong", [0.5] * sw.NDIM, 2)
    cand["config"]["n_kv_heads"] = 1
    cand["config"]["loops_per_group"] = [99] * int(cand["config"]["n_groups"])
    assert "loops_per_group" in (sw.validate(cand) or "")
