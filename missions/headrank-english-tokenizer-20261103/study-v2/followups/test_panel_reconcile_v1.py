#!/usr/bin/env python3
"""Tests for panel_reconcile_v1 (SCO-827). CPU-only, no GPU, no training, no network.

Run from the Tensor64 checkout:
    uv run --offline --no-project --with numpy --with tokenizers --with pytest \
        python -B -m pytest -q -p no:cacheprovider missions/headrank-english-tokenizer-20261103/study-v2/followups/test_panel_reconcile_v1.py

The real-data tests read the pinned private inputs (source corpus, stored tokenizers) and the
read-only SCO-637 panel; they fail loudly, never skip, if a pin is missing or changed.
"""
from __future__ import annotations

import functools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import panel_reconcile_v1 as pr  # noqa: E402


# ---------------------------------------------------------------- shared real-data fixtures
@functools.lru_cache(maxsize=None)
def inputs():
    return pr.load_inputs()


@functools.lru_cache(maxsize=None)
def tokenizers_():
    return pr.load_tokenizers()


@functools.lru_cache(maxsize=None)
def measured():
    return pr.measure_panels(inputs(), tokenizers_()[0])


@functools.lru_cache(maxsize=None)
def fit_index():
    return pr.FitIndex([r["text"] for r in inputs()["train"]])


def synth_units(n=40, seed=3):
    rng = np.random.default_rng(seed)
    units = []
    for i in range(n):
        b = int(rng.integers(40, 400))
        base = max(1, int(b / rng.uniform(3.0, 5.0)))
        units.append({"id": "u%d" % i, "stratum": "s%d" % (i % 3), "bytes": b, "texts": ["x"],
                      "tokens": {"native16K": base, "Lightning": base + int(rng.integers(-2, 6)), "Mellum": base + int(rng.integers(-2, 8))}})
    return units


# ---------------------------------------------------------------- pure arithmetic
def test_delta_block_and_pct():
    assert pr.pct(5.0, 4.0) == 25.0
    assert pr.pct(1.0, 0) is None
    d = pr.delta_block({"native16K": 4.0, "Lightning": 5.0, "Mellum": 2.0})
    assert d["native16K_over_Mellum_pct"] == 100.0
    assert d["Mellum_over_native16K_pct"] == -50.0
    assert d["Lightning_over_native16K_pct"] == 25.0


def test_stratum_decomposition_is_additive_and_shares_sum_to_one():
    units = synth_units()
    total = pr.summarize(units)
    tab = pr.by_stratum(units)
    rows = tab["strata"]
    assert abs(sum(r["byte_share"] for r in rows) - 1.0) < 1e-12
    assert sum(r["bytes"] for r in rows) == total["bytes"]
    assert abs(sum(r["contribution_pp_vs_Mellum"] for r in rows) - total["delta_pct"]["native16K_over_Mellum_pct"]) < 1e-9
    assert abs(sum(r["contribution_pp_vs_Lightning"] for r in rows) - total["delta_pct"]["native16K_over_Lightning_pct"]) < 1e-9
    assert max(tab["decomposition_residual_pp"].values()) < 1e-9


def test_bootstrap_is_deterministic_for_a_seed_and_varies_with_seed_and_stream():
    units = synth_units()
    a, sa = pr.bootstrap(units, 500, seed=pr.SEED, stream=1)
    b, sb = pr.bootstrap(units, 500, seed=pr.SEED, stream=1)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert all(np.array_equal(sa[k], sb[k]) for k in sa)
    c, _ = pr.bootstrap(units, 500, seed=pr.SEED + 1, stream=1)
    d, _ = pr.bootstrap(units, 500, seed=pr.SEED, stream=2)
    key = "native16K_vs_Mellum"
    assert c["pairs"][key]["delta_pct_ci95"] != a["pairs"][key]["delta_pct_ci95"]
    assert d["pairs"][key]["delta_pct_ci95"] != a["pairs"][key]["delta_pct_ci95"]
    p = a["pairs"][key]
    lo, hi = p["ratio_ci95"]
    assert lo < p["ratio_point"] < hi
    assert abs(p["delta_pct_ci95"][0] - (lo - 1.0) * 100.0) < 1e-12 and abs(p["delta_pct_ci95"][1] - (hi - 1.0) * 100.0) < 1e-12
    assert a["seed"] == pr.SEED and a["n_boot"] == 500


def test_bootstrap_ci_collapses_when_units_are_identical():
    units = [{"id": str(i), "stratum": "s", "bytes": 100, "texts": ["x"], "tokens": {"native16K": 20, "Lightning": 25, "Mellum": 25}} for i in range(10)]
    b, _ = pr.bootstrap(units, 200, seed=1, stream=1)
    p = b["pairs"]["native16K_vs_Mellum"]
    assert p["ratio_ci95"][0] == p["ratio_ci95"][1] == p["ratio_point"] == 1.25


def test_gram_array_never_crosses_text_boundaries():
    assert pr.gram_array(["abcd", "abcd"]).size == 2          # 1 gram per text, none across the joint
    assert pr.gram_array(["abc"]).size == 0
    assert pr.gram_array(["abcde"]).size == 2
    g = pr.gram_array(["abcd"])
    assert int(g[0]) == (ord("a") << 24) | (ord("b") << 16) | (ord("c") << 8) | ord("d")
    try:
        pr.gram_array(["a\x00bcd"])
        raise AssertionError("NUL accepted")
    except ValueError:
        pass


def test_coverage_counts_on_a_tiny_fit_corpus():
    fit = pr.FitIndex(["the cat sat on the mat", "the dog ran"])
    assert fit.words["the"] == 3
    cov = pr.coverage(["the cat ran far"], fit)
    assert cov["word_occurrences"] == 4 and cov["word_occurrence_in_fit"] == 3
    assert cov["word_types"] == 4 and cov["word_types_in_fit"] == 3
    assert cov["word_occurrence_unseen_share"] == 0.25
    full = pr.coverage(["the cat sat on the mat"], fit)
    assert full["gram_occurrence_share"] == 1.0 and full["gram_type_share"] == 1.0 and full["word_type_share"] == 1.0


def test_rank_and_spearman():
    assert list(pr.rank_avg([10, 20, 20, 30])) == [1.0, 2.5, 2.5, 4.0]
    assert abs(pr.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(pr.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12
    assert pr.spearman([1, 2], [1, 2]) is None
    assert pr.spearman([1, 1, 1], [1, 2, 3]) is None


def test_dose_bins_partition_every_unit_once():
    units = synth_units(30)
    covs = [{"gram_cov": float(i) / 30.0, "word_cov": 1.0} for i in range(30)]
    ucov = [("p1" if i % 2 else "p2", u, c) for i, (u, c) in enumerate(zip(units, covs))]
    bins = pr.dose_bins(ucov, [0.25, 0.5, 0.75], n_boot=50, seed=pr.SEED)
    assert len(bins) == 4
    assert sum(v["units"] for b in bins for v in b["panels"].values()) == 30


# ---------------------------------------------------------------- real data: SCO-637 reproduction
def test_panel2_pooled_matches_sco637_to_6_decimals():
    m = measured()
    p2 = m["pooled"]["panel2_pooled"]
    assert (len(inputs()["included"]), len(inputs()["rejected"])) == (75, 21)
    assert p2["bytes"] == 11451 and p2["units"] == 75
    assert p2["tokens"] == {"native16K": 2964, "Lightning": 2842, "Mellum": 2826}
    assert round(p2["bytes_per_token"]["native16K"], 6) == 3.863360
    assert round(p2["bytes_per_token"]["Lightning"], 6) == 4.029205
    assert round(p2["bytes_per_token"]["Mellum"], 6) == 4.052017
    # SCO-637 section 5 deltas (Mellum +4.88, Lightning +4.29 over native16K, pooled)
    assert round(p2["delta_pct"]["Mellum_over_native16K_pct"], 2) == 4.88
    assert round(p2["delta_pct"]["Lightning_over_native16K_pct"], 2) == 4.29
    # parts, as in SECOND_PANEL_v1.md section 5
    pr_ = m["pooled"]["panel2_prompt"]["bytes_per_token"]
    rf = m["pooled"]["panel2_reference"]["bytes_per_token"]
    assert [round(pr_[c], 6) for c in pr.CANDS] == [3.586921, 3.810906, 3.790901]
    assert [round(rf[c], 6) for c in pr.CANDS] == [4.053531, 4.174780, 4.229352]
    assert all(v == 0 for v in m["roundtrip_failures"]["panel2"].values())


def test_first_panel_matches_aggregate_results_json():
    m = measured()
    rep = pr.reproduction(inputs(), m)
    p1 = m["pooled"]["panel1_assistant"]
    assert p1["bytes"] == 153850 and p1["units"] == 444
    assert p1["tokens"] == {"native16K": 32915, "Lightning": 36779, "Mellum": 37447}
    assert [round(p1["bytes_per_token"][c], 6) for c in pr.CANDS] == [4.674161, 4.183094, 4.108473]
    assert round(p1["delta_pct"]["native16K_over_Lightning_pct"], 2) == 11.74
    assert round(p1["delta_pct"]["native16K_over_Mellum_pct"], 2) == 13.77
    for c in pr.CANDS:
        fp = rep["first_panel"][c]
        assert fp["match_exact"], c
        assert fp["got_by_source"] == fp["aggregate_by_source"], c
        assert fp["got_assistant_tokens"] == fp["aggregate_assistant_tokens"]
        assert fp["got_user_tokens"] == fp["aggregate_user_tokens"]
    assert all(v["match_6dp"] for v in rep["sco637_pooled_bytes_per_token"].values())
    pu = m["pooled"]["panel1_user"]
    assert pu["bytes"] == 101662 and pu["units"] == 439
    assert [round(pu["bytes_per_token"][c], 6) for c in pr.CANDS] == [4.448713, 4.268464, 4.228165]
    assert all(v == 0 for k in ("panel1_assistant", "panel1_user") for v in m["roundtrip_failures"][k].values())


def test_strata_byte_shares_and_families():
    m = measured()
    s1 = {r["stratum"]: r for r in m["by_stratum"]["panel1_assistant"]["strata"]}
    assert set(s1) == {"everyday-conversations", "explore-instruct-rewrite", "openhermes-50k"}
    assert s1["openhermes-50k"]["bytes"] == 124625 and abs(s1["openhermes-50k"]["byte_share"] - 124625 / 153850) < 1e-12
    s2 = {r["stratum"]: r for r in m["by_stratum"]["panel2_pooled"]["strata"]}
    assert len(s2) == 12 and sum(r["units"] for r in s2.values()) == 75
    assert {f for fams in pr.P2_GROUPS.values() for f in fams} == set(s2)
    g = m["panel2_groups"]["groups"]
    assert sum(v["bytes"] for v in g.values()) == 11451 and sum(v["units"] for v in g.values()) == 75


# ---------------------------------------------------------------- real data: bootstrap determinism
def test_bootstrap_real_panels_are_identical_across_two_runs():
    m = measured()
    for panel in ("panel1_assistant", "panel2_pooled"):
        units = m["units"][panel]
        a, _ = pr.bootstrap(units, pr.N_BOOT, pr.SEED, pr.STREAMS[panel])
        b, _ = pr.bootstrap(units, pr.N_BOOT, pr.SEED, pr.STREAMS[panel])
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        assert a["n_boot"] == 2000 and a["seed"] == 827
        ci = a["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"]
        assert ci == m["bootstrap"][panel]["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"]
    # panel 1's interval is wholly above zero, panel 2's wholly below: the inversion is not row-sampling noise
    b1 = m["bootstrap"]["panel1_assistant"]["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"]
    b2 = m["bootstrap"]["panel2_pooled"]["pairs"]["native16K_vs_Mellum"]["delta_pct_ci95"]
    assert b1[0] > 0 > b2[1]


def test_full_measurement_rerun_gives_identical_bootstrap():
    first = measured()
    second = pr.measure_panels(inputs(), tokenizers_()[0])
    for key in ("bootstrap", "panel_gap", "pooled", "by_stratum", "panel2_groups"):
        assert json.dumps(first[key], sort_keys=True) == json.dumps(second[key], sort_keys=True), key


# ---------------------------------------------------------------- real data: overlap counts
def test_overlap_counts_against_the_native_fit_corpus():
    fit = fit_index()
    m = measured()
    tr = inputs()["train"]
    assert fit.texts == 8426 and fit.bytes == 11798376          # train assistant messages, as in aggregate_results.json
    assert {r["source"] for r in tr} == set(pr.study.TRAIN_SOURCES)
    assert not ({r["source"] for r in tr} & {r["source"] for r in inputs()["dev"]})  # source-disjoint by construction
    flat = lambda us: [t for u in us for t in u["texts"]]
    c1 = pr.coverage(flat(m["units"]["panel1_assistant"]), fit)
    c2 = pr.coverage(flat(m["units"]["panel2_pooled"]), fit)
    assert (c1["word_occurrences"], c1["word_occurrence_in_fit"], c1["gram_occurrences"], c1["gram_occurrences_in_fit"]) == (24588, 23889, 152518, 147232)
    assert (c2["word_occurrences"], c2["word_occurrence_in_fit"], c2["gram_occurrences"], c2["gram_occurrences_in_fit"]) == (1846, 1710, 11001, 10430)
    assert (c1["word_types"], c1["word_types_in_fit"], c1["gram_types"], c1["gram_types_in_fit"]) == (4935, 4482, 23982, 20726)
    assert (c2["word_types"], c2["word_types_in_fit"], c2["gram_types"], c2["gram_types_in_fit"]) == (722, 663, 4789, 4387)
    # text taken from the fit corpus itself is fully covered (sanity of the index)
    own = pr.coverage([tr[0]["text"], tr[1]["text"]], fit)
    assert own["gram_occurrence_share"] == 1.0 and own["word_occurrence_share"] == 1.0


# ---------------------------------------------------------------- word-tail buckets and span profile
def test_word_bucket_edges_and_is_multiword():
    assert [pr.word_bucket(n) for n in (0, 1, 5, 6, 10_000)] == ["unseen", "fit_count_1_to_5", "fit_count_1_to_5", "fit_count_gt5", "fit_count_gt5"]
    assert not pr.is_multiword(" word") and not pr.is_multiword("word ") and not pr.is_multiword("  word\n")
    assert pr.is_multiword("of the") and pr.is_multiword(" of the") and pr.is_multiword("a\nb")
    assert not pr.is_multiword("") and not pr.is_multiword("   ")


def test_word_tail_buckets_are_a_partition_and_standardisation_weights_sum_to_one():
    m = measured()
    panels = {k: m["units"][k] for k in ("panel1_assistant", "panel1_user", "panel2_pooled")}
    wt = pr.word_tail(panels, tokenizers_()[0], fit_index())["panels"]
    for name in panels:
        b = wt[name]["buckets"]
        assert sum(b[k]["occurrences"] for k in pr.WORD_BUCKETS) == wt[name]["word_occurrences"]
        assert math.isclose(sum(b[k]["share"] for k in pr.WORD_BUCKETS), 1.0, abs_tol=1e-12)
    std = wt["panel2_standardised_to_panel1_bucket_mix"]
    assert math.isclose(sum(std["weights"].values()), 1.0, abs_tol=1e-12)
    # the same word counts used for panel 2 as in the overlap test
    assert wt["panel2_pooled"]["word_occurrences"] == 1846 and wt["panel1_assistant"]["word_occurrences"] == 24588


def test_span_profile_token_and_byte_totals_match_the_pooled_counts():
    m = measured()
    toks = tokenizers_()[0]
    groups = {k: [t for u in m["units"][k] for t in u["texts"]] for k in ("panel1_assistant", "panel2_pooled")}
    sp_ = pr.span_profile(groups, toks)["groups"]
    for k in groups:
        pooled = m["pooled"][k]
        for c in pr.CANDS:
            g = sp_[k][c]
            assert g["tokens"] == pooled["tokens"][c]            # offsets path counts exactly the encode_text tokens
            assert g["span_bytes"] == pooled["bytes"]            # spans tile the text exactly
            assert 0 <= g["multiword_tokens"] <= g["tokens"] and 0 <= g["multiword_span_bytes"] <= g["span_bytes"]


def test_standardise_by_bins_identity_and_weights():
    units = synth_units(60)
    covs = [{"gram_cov": float(i) / 60.0, "word_cov": 1.0} for i in range(60)]
    ucov = [("p1" if i % 2 else "p2", u, c) for i, (u, c) in enumerate(zip(units, covs))]
    bins = pr.dose_bins(ucov, [0.25, 0.5, 0.75], n_boot=20, seed=pr.SEED)
    self_std = pr.standardise_by_bins(bins, "p1", "p1")
    own = pr.summarize([u for p, u, _ in ucov if p == "p1"])
    assert math.isclose(sum(self_std["weights"]), 1.0, abs_tol=1e-12)
    # re-weighting a panel by its own per-bin byte mix reproduces its pooled bytes/token exactly (bytes-weighted harmonic pooling)
    for c in pr.CANDS:
        assert math.isclose(self_std["bytes_per_token"][c], own["bytes_per_token"][c], rel_tol=1e-12)
    cross = pr.standardise_by_bins(bins, "p1", "p2")
    assert cross["bins_used"] == 4 and math.isclose(sum(cross["weights"]), 1.0, abs_tol=1e-12)


# ---------------------------------------------------------------- phrase (word n-gram) overlap
def test_phrase_index_counts_and_boundaries_on_a_tiny_corpus():
    idx = pr.PhraseIndex(["the cat sat on the mat", "a dog"], orders=(2, 3))
    assert len(idx.vocab) == 7 and idx.keys[2].size == 5 + 1 and idx.keys[3].size == 4      # n-grams stay inside each text
    c = idx.coverage(["the cat sat", "sat on the", "cat sat zebra", "mat a"])               # "mat a" is its own text, and is not a fit bigram
    assert c["word_3gram_occurrences"] == 3 and c["word_3gram_occurrences_in_fit"] == 2      # "cat sat zebra" holds an unseen word: miss
    assert c["word_2gram_occurrences"] == 2 + 2 + 2 + 1 and c["word_2gram_occurrences_in_fit"] == 2 + 2 + 1 + 0
    assert pr.PhraseIndex(["x"], orders=(3,)).coverage(["x y"])["word_3gram_occurrence_share"] is None


def test_phrase_block_counts_match_word_counts_on_real_panels():
    m = measured()
    idx = pr.PhraseIndex([r["text"] for r in inputs()["train"]])
    for k in ("panel1_assistant", "panel2_pooled"):
        texts = [t for u in m["units"][k] for t in u["texts"]]
        c = idx.coverage(texts)
        per_text = [len(pr.study.WORD.findall(t)) for t in texts]
        assert c["word_3gram_occurrences"] == sum(max(0, n - 2) for n in per_text)
        assert c["word_2gram_occurrences"] == sum(max(0, n - 1) for n in per_text)
        assert 0 <= c["word_3gram_occurrences_in_fit"] <= c["word_3gram_occurrences"]
    own = idx.coverage([r["text"] for r in inputs()["train"][:20]])
    assert own["word_3gram_occurrences"] > 0 and own["word_3gram_occurrence_share"] == 1.0   # fit text is fully covered


def test_control_split_is_deterministic_and_large_enough():
    inp = inputs()
    a, ba = pr.control_split(inp, 153850, pr.SEED)
    b, bb = pr.control_split(inp, 153850, pr.SEED)
    assert a == b and ba == bb and ba >= 153850 and len(set(a)) == len(a)
    assert pr.control_split(inp, 153850, pr.SEED + 1)[0] != a


def test_dose_bins_key_parameter_names_the_edges_and_changes_the_binned_field():
    units = synth_units(30)
    ucov = [("p1" if i % 2 else "p2", u, {"x": float(i) / 30.0}) for i, u in enumerate(units)]
    bins = pr.dose_bins(ucov, [0.5], n_boot=20, seed=pr.SEED, key="x", stream_base=50)
    assert [set(b) - {"panels"} for b in bins] == [{"x_lo", "x_hi"}] * 2
    assert bins[0]["x_hi"] == 0.5 and bins[1]["x_lo"] == 0.5
    assert sum(v["units"] for b in bins for v in b["panels"].values()) == 30


def test_phrase_block_bins_partition_the_units():
    m = measured()
    a = pr.phrase_block(inputs(), m["units"], m["by_stratum"], n_boot=50, seed=pr.SEED)
    d = a["dose_bins_word_3gram"]
    for panel, n in (("panel1_assistant", 444), ("panel2_pooled", 75)):
        binned = sum(row["panels"][panel]["units"] for row in d["bins"] if panel in row["panels"])
        assert binned + d["units_without_3grams"][panel] == n
    assert len(a["stratum_points"]) == 15 and a["control_holdout_from_train"]["word_3gram_occurrences"] > 0


def test_length_by_coverage_cells_partition_the_units():
    units = synth_units(60)
    ucov = [("panel1_assistant" if i % 2 else "panel2_pooled", u, {"phrase3_cov": (i % 10) / 10.0}) for i, u in enumerate(units)]
    out = pr.length_by_coverage(ucov, 0.3, n_boot=20, seed=pr.SEED)
    assert len(out["cells"]) == 12
    assert sum(c["units"] for c in out["cells"]) == 60                      # every unit lands in exactly one panel x length x side cell
    again = pr.length_by_coverage(ucov, 0.3, n_boot=20, seed=pr.SEED)
    assert json.dumps(out, sort_keys=True) == json.dumps(again, sort_keys=True)
