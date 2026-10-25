"""Purely synthetic CE/KD paired-seed analysis regression tests.

No frozen Q16 or real held-out evaluation data are imported.
"""
import hashlib
import json

import numpy as np
import pytest

from paired_kd_analysis import analyze, canonical_bytes, load_frozen, paired_permutation, validate_config
from paired_kd_power import simulate


def config():
    return {
        "trial_id": "SYNTHETIC_UNIT_TEST_ONLY",
        "score_panel_sha256": "a" * 64,
        "train_manifest_sha256": "b" * 64,
        "student_arch_sha256": "c" * 64,
        "student_tokenizer_sha256": "d" * 64,
        "optimizer_schedule_sha256": "e" * 64,
        "scorer_policy_sha256": "f" * 64,
        "control": "CE",
        "kd_arms": ["KD"],
        "paired_identity_fields": ["init_weights_sha256", "training_stream_sha256"],
        "seeds": [1996, 1997, 2027, 2028, 2029, 2030, 2031, 2032],
        "min_gain_bpb": 0.01,
        "bootstrap_seed": 14159,
        "bootstrap_draws": 350,
        "families": {"equal_step": {}, "equal_gpu_hour": {"relative_budget_tolerance": 0.01}},
        "looks": [{"n_seeds": 3, "alpha": 0.0},
                  {"n_seeds": 5, "alpha": 0.03125},
                  {"n_seeds": 8, "alpha": 0.01875}],
        "confirmatory_contrasts": [{"family": "equal_step", "arm": "KD", "alpha_weight": 1.0}],
    }


def synthetic(cfg, count=5, gain=0.03, seed_noise=0.0, doc_noise=0.0):
    rng = np.random.default_rng(98765)
    rows = []
    for family in cfg["families"]:
        for seed in cfg["seeds"][:count]:
            effect = gain + rng.normal(0, seed_noise)
            by_doc = rng.normal(0, doc_noise, 40)
            for arm in [cfg["control"], *cfg["kd_arms"]]:
                docs = [{"id": f"doc-{i:03d}", "domain": "assistant" if i % 2 else "factual",
                         "bytes": 100 + i, "bpb": 1.2 - (effect + by_doc[i] if arm != cfg["control"] else 0)}
                        for i in range(40)]
                rows.append({"family": family, "seed": seed, "arm": arm,
                             **{field: cfg[field] for field in (
                                 "student_arch_sha256", "student_tokenizer_sha256",
                                 "optimizer_schedule_sha256", "scorer_policy_sha256")},
                             "init_weights_sha256": hashlib.sha256(f"init/{family}/{seed}".encode()).hexdigest(),
                             "training_stream_sha256": hashlib.sha256(f"stream/{family}/{seed}".encode()).hexdigest(),
                             "train_steps": 100 if family == "equal_step" else (120 if arm == cfg["control"] else 90),
                             "train_gpu_hours": (1.0 if family == "equal_step" else
                                                 2.0 if arm == cfg["control"] else 1.0),
                             "eval_gpu_hours": 0.0, "other_gpu_hours": 0.0,
                             "cache_id": (f"cache-{arm}" if arm != cfg["control"] else None),
                             "cache_gpu_hours": (0.0 if family == "equal_step" or arm == cfg["control"] else count * 1.0),
                             "documents": docs})
    return {"trial_id": cfg["trial_id"], "score_panel_sha256": cfg["score_panel_sha256"],
            "train_manifest_sha256": cfg["train_manifest_sha256"], "runs": rows}


def test_known_positive_gain_and_sequential_early_stop():
    cfg = config()
    result = analyze(cfg, synthetic(cfg, count=5))
    contrast = result["families"]["equal_step"]["contrasts"]["KD"]
    assert contrast["mean_gain_bpb"] == pytest.approx(0.03)
    assert contrast["permutation_p_vs_min_gain"] == pytest.approx(1/32)
    assert contrast["descriptive_95pct_bootstrap_ci"][0] > cfg["min_gain_bpb"]
    assert contrast["verdict"] == "PASS_STATISTICAL_ONLY"
    assert result["families"]["equal_gpu_hour"]["contrasts"]["KD"]["verdict"] == "EXPLORATORY_NO_DECISION"
    with pytest.raises(ValueError, match="five-seed early stop already PASSED"):
        analyze(cfg, synthetic(cfg, count=8))
    # A failed five-seed look may legitimately reach the eight-seed look.
    eight = analyze(cfg, synthetic(cfg, count=8, gain=0.0))
    assert eight["families"]["equal_step"]["contrasts"]["KD"]["verdict"] == "INCONCLUSIVE"


def test_three_seed_pilot_never_claims_win():
    cfg = config()
    result = analyze(cfg, synthetic(cfg, count=3, gain=0.1))
    contrast = result["families"]["equal_step"]["contrasts"]["KD"]
    assert contrast["permutation_p_vs_min_gain"] == 0.125
    assert contrast["verdict"] == "PILOT_NO_DECISION"


def test_null_false_positive_with_exact_seed_test_and_power_null():
    rng = np.random.default_rng(17)
    sampled = rng.normal(0.01, 0.008, (1024, 5))
    p = np.array([paired_permutation(v, 0.01) for v in sampled])
    # One-sided exact 5-seed alpha=.03125: under a symmetric null, rejection
    # occurs only when all five centered seed effects are positive.
    assert np.mean(p <= 0.03125) <= 0.06
    cfg = config()
    out = simulate(cfg, scenario={"name": "null", "seed_sd_bpb": 0.008,
                                "shared_doc_sd_bpb": 0.075, "seed_doc_sd_bpb": 0.075},
                   trials=1200, boot_draws=120, rng_seed=31337,
                   gains=(cfg["min_gain_bpb"],), doc_counts=(1024,))
    assert out["results"][-1]["cumulative_power"] <= 0.08


def test_config_hash_changes_fail(tmp_path):
    cfg = config()
    path = tmp_path / "prereg.json"
    path.write_text(json.dumps(cfg))
    digest = hashlib.sha256(canonical_bytes(cfg)).hexdigest()
    assert load_frozen(path, digest) == cfg
    cfg["min_gain_bpb"] = 0.011
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="CONFIG HASH MISMATCH"):
        load_frozen(path, digest)


def test_alignment_and_hour_guards():
    cfg = config()
    raw = synthetic(cfg, count=5)
    raw["runs"][0]["documents"][0]["id"] = "different"
    with pytest.raises(ValueError, match="document IDs"):
        analyze(cfg, raw)
    raw = synthetic(cfg, count=5)
    next(r for r in raw["runs"] if r["family"] == "equal_gpu_hour" and r["arm"] == "KD")["train_gpu_hours"] += .5
    with pytest.raises(ValueError, match="unbalanced"):
        analyze(cfg, raw)
    raw = synthetic(cfg, count=5)
    raw["runs"] = [r for r in raw["runs"] if r["seed"] != 1997]  # forbidden skipped seed
    with pytest.raises(ValueError, match="prefix"):
        analyze(cfg, raw)


def test_identical_deterministic_output_and_paired_positive_ci():
    cfg = config()
    raw = synthetic(cfg, count=5, seed_noise=0.002, doc_noise=0.003)
    first = analyze(cfg, raw)
    second = analyze(cfg, raw)
    assert canonical_bytes(first) == canonical_bytes(second)
    assert first["config_sha256"] == hashlib.sha256(canonical_bytes(cfg)).hexdigest()
    assert first["score_input_sha256"] == hashlib.sha256(canonical_bytes(raw)).hexdigest()
    assert first["families"]["equal_step"]["contrasts"]["KD"]["mean_gain_bpb"] > .01


def test_teacher_vs_teacher_descriptive_only():
    cfg = config()
    cfg["kd_arms"].append("KD_B")
    raw = synthetic(cfg, count=5)
    for row in raw["runs"]:
        if row["arm"] == "KD_B":
            for doc in row["documents"]:
                doc["bpb"] += .004  # KD_B consistently worse than KD
    result = analyze(cfg, raw)
    for fam in cfg["families"]:
        pair = result["families"][fam]["kd_pairwise_exploratory"]["KD__vs__KD_B"]
        assert pair["mean_bpb_difference"] == pytest.approx(-.004)
        assert pair["verdict"] == "EXPLORATORY_NO_DECISION"


def test_ce_vs_ce_recipe_arms_allow_explicitly_unshared_receipts():
    cfg = config()
    cfg["control"] = "CE_BASE"
    cfg["kd_arms"] = ["CE_MIXED"]
    cfg["paired_identity_fields"] = []
    cfg["confirmatory_contrasts"][0]["arm"] = "CE_MIXED"
    raw = synthetic(cfg, count=8, gain=0.005)
    # Distinct CE recipes can use distinct initialization and data-stream receipts;
    # seed order, score panel, model/scorer contract, and per-document coverage
    # remain paired and validated.
    for row in raw["runs"]:
        if row["arm"] == "CE_MIXED":
            row["init_weights_sha256"] = hashlib.sha256(b"mixed-init").hexdigest()
            row["training_stream_sha256"] = hashlib.sha256(b"mixed-stream").hexdigest()
    out = analyze(cfg, raw)
    assert out["look"] == 8
    assert out["families"]["equal_step"]["contrasts"]["CE_MIXED"]["mean_gain_bpb"] == pytest.approx(0.005)


def test_cli_roundtrip_and_external_hash_refusal(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    cfg = config()
    config_path = tmp_path / "frozen.json"
    scores_path = tmp_path / "input.json"
    out_path = tmp_path / "results.json"
    config_path.write_text(json.dumps(cfg))
    scores_path.write_text(json.dumps(synthetic(cfg, count=3)))
    pinned = hashlib.sha256(canonical_bytes(cfg)).hexdigest()
    script = Path(__file__).resolve().parents[1] / "paired_kd_analysis.py"
    argv = [sys.executable, str(script), "--config", str(config_path),
            "--expected-config-sha256", pinned, "--scores", str(scores_path),
            "--output", str(out_path)]
    proc = subprocess.run(argv, capture_output=True, text=True, check=True)
    assert "seeds=" in proc.stdout
    data = json.loads(out_path.read_text())
    assert data["look"] == 3
    repeat = subprocess.run(argv, capture_output=True, text=True)
    assert repeat.returncode != 0
    assert "output already exists" in repeat.stderr
    redirect = argv[:-1] + [str(config_path)]
    blocked = subprocess.run(redirect, capture_output=True, text=True)
    assert blocked.returncode != 0
    assert "output must differ" in blocked.stderr
    assert json.loads(config_path.read_text()) == cfg
    cfg["min_gain_bpb"] += .001
    config_path.write_text(json.dumps(cfg))
    refusal = subprocess.run(argv[:-1] + [str(tmp_path / "new-output.json")],
                            capture_output=True, text=True)
    assert refusal.returncode != 0
    assert "CONFIG HASH MISMATCH" in refusal.stderr


def test_fractional_original_byte_count_refused():
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["documents"][0]["bytes"] = 100.5
    with pytest.raises(ValueError, match="exactly representable integers"):
        analyze(cfg, raw)


def test_domain_specific_paired_gains_do_not_change_primary_verdict():
    cfg = config()
    raw = synthetic(cfg, count=5, gain=0.03)
    for row in raw["runs"]:
        if row["arm"] == "KD":
            for doc in row["documents"]:
                # Factual docs benefit; assistant docs regress. The pooled
                # treatment remains a weighted document-and-seed average.
                if doc["domain"] == "assistant":
                    doc["bpb"] += 0.05
                else:
                    doc["bpb"] -= 0.01
    out = analyze(cfg, raw)
    contrast = out["families"]["equal_step"]["contrasts"]["KD"]
    by = contrast["by_domain_descriptive"]
    assert by["assistant"]["mean_gain_bpb"] == pytest.approx(-0.02)
    assert by["factual"]["mean_gain_bpb"] == pytest.approx(0.04)
    assert by["assistant"]["documents"] == by["factual"]["documents"] == 20
    assert all(r["verdict"] == "DESCRIPTIVE_NO_DECISION" for r in by.values())
    weighted = sum(v["mean_gain_bpb"] * v["original_utf8_bytes"] for v in by.values()) / sum(
        v["original_utf8_bytes"] for v in by.values())
    assert weighted == pytest.approx(contrast["mean_gain_bpb"])
    assert canonical_bytes(analyze(cfg, raw)) == canonical_bytes(out)



@pytest.mark.parametrize("field", [
    "init_weights_sha256", "training_stream_sha256",
    "student_arch_sha256", "student_tokenizer_sha256",
    "optimizer_schedule_sha256", "scorer_policy_sha256",
])
def test_frozen_paired_identity_fail_closed(field):
    cfg = config()
    raw = synthetic(cfg, count=3)
    kd = next(r for r in raw["runs"] if r["arm"] == "KD" and r["family"] == "equal_step")
    kd[field] = hashlib.sha256(f"wrong/{field}".encode()).hexdigest()
    with pytest.raises(ValueError, match=field):
        analyze(cfg, raw)


def test_missing_or_malformed_pair_hash_fails():
    cfg = config()
    raw = synthetic(cfg, count=3)
    row = raw["runs"][0]
    del row["init_weights_sha256"]
    with pytest.raises(ValueError, match="init_weights_sha256"):
        analyze(cfg, raw)
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["training_stream_sha256"] = "not-a-sha"
    with pytest.raises(ValueError, match="training_stream_sha256"):
        analyze(cfg, raw)



def test_power_cli_pins_config_and_refuses_overwrite(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    cfg = config()
    conf = tmp_path / "frozen.json"
    dest = tmp_path / "power.json"
    conf.write_text(json.dumps(cfg))
    digest = hashlib.sha256(canonical_bytes(cfg)).hexdigest()
    runner = Path(__file__).resolve().parents[1] / "paired_kd_power.py"
    command = [sys.executable, str(runner), "--config", str(conf),
               "--expected-config-sha256", digest,
               "--output", str(dest), "--trials", "100", "--bootstrap-draws", "100"]
    first = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "power scenarios" in first.stdout
    assert json.loads(dest.read_text())["config_sha256"] == digest
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert "output already exists" in repeated.stderr



@pytest.mark.parametrize("alphas", [
    [0.0, 0.025, 0.025], [0.0, 0.05, 0.0],
    [0.01, 0.03125, 0.00875], [0.0, float("nan"), 0.01875],
])
def test_preregistered_alpha_spending_cannot_be_reassigned(alphas):
    cfg = config()
    for look, alpha in zip(cfg["looks"], alphas):
        look["alpha"] = alpha
    with pytest.raises(ValueError, match="alpha spending MUST"):
        validate_config(cfg)


def test_power_model_rejects_unmodeled_multiple_confirmatory_arms():
    cfg = config()
    cfg["kd_arms"].append("KD_B")
    cfg["confirmatory_contrasts"] = [
        {"family": "equal_step", "arm": name, "alpha_weight": 0.5}
        for name in cfg["kd_arms"]
    ]
    validate_config(cfg)
    with pytest.raises(ValueError, match="exactly one full-alpha"):
        simulate(cfg, scenario={"name": "null", "seed_sd_bpb": 0.008,
                                "shared_doc_sd_bpb": 0.075, "seed_doc_sd_bpb": 0.075},
                 trials=100, boot_draws=100, rng_seed=7, gains=(0.01,), doc_counts=(1024,))



@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -0.5, "1.0", True])
def test_confirmation_alpha_weights_must_be_finite_positive_numbers(bad):
    cfg = config()
    cfg["confirmatory_contrasts"][0]["alpha_weight"] = bad
    with pytest.raises(ValueError, match="alpha weights must be finite"):
        validate_config(cfg)


@pytest.mark.parametrize("field,bad", [
    ("bootstrap_seed", 7.2), ("bootstrap_seed", True), ("bootstrap_seed", -1),
    ("bootstrap_draws", 199.9), ("bootstrap_draws", True), ("bootstrap_draws", 99),
])
def test_frozen_bootstrap_settings_require_valid_integers(field, bad):
    cfg = config()
    cfg[field] = bad
    with pytest.raises(ValueError, match=field):
        validate_config(cfg)


def test_boolean_train_steps_cannot_pass_integer_check():
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["train_steps"] = True
    with pytest.raises(ValueError, match="positive integer training steps"):
        analyze(cfg, raw)



@pytest.mark.parametrize("tamper", ["alpha", "weights", "bootstrap", "scorer"])
def test_direct_analyze_does_not_bypass_config_validation(tamper):
    cfg = config()
    raw = synthetic(cfg, count=3)
    if tamper == "alpha":
        cfg["looks"][1]["alpha"] = 0.024
    elif tamper == "weights":
        cfg["confirmatory_contrasts"][0]["alpha_weight"] = float("nan")
    elif tamper == "bootstrap":
        cfg["bootstrap_draws"] = 1.25
    else:
        cfg["scorer_policy_sha256"] = "not-a-hash"
    # Previously these direct library calls went straight into row matching
    # and could produce or attempt to produce an unregistered analysis.
    with pytest.raises(ValueError):
        analyze(cfg, raw)



def test_direct_power_simulation_cannot_bypass_alpha_validation():
    cfg = config()
    cfg["looks"][1]["alpha"] = 0.04
    cfg["looks"][2]["alpha"] = 0.01
    with pytest.raises(ValueError, match="alpha spending MUST"):
        simulate(cfg, scenario={"name": "null", "seed_sd_bpb": 0.008,
                                "shared_doc_sd_bpb": 0.075, "seed_doc_sd_bpb": 0.075},
                 trials=100, boot_draws=100, rng_seed=13, gains=(0.01,), doc_counts=(1024,))



@pytest.mark.parametrize("field,bad", [
    ("id", 1), ("id", None), ("id", "  "),
    ("domain", None), ("domain", 0), ("domain", "\t"),
])
def test_nonstring_or_blank_document_identity_is_rejected(field, bad):
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["documents"][0][field] = bad
    with pytest.raises(ValueError, match=f"document {field} must be a nonblank string"):
        analyze(cfg, raw)


@pytest.mark.parametrize("bad", [2**53 + 1, 2**64, True, "123"])
def test_unrepresentable_or_coerced_document_byte_counts_are_rejected(bad):
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["documents"][0]["bytes"] = bad
    with pytest.raises(ValueError, match="exactly representable integers"):
        analyze(cfg, raw)



@pytest.mark.parametrize("bad", ["1.0", True, float("nan"), float("inf"), -1.0])
def test_gpu_hour_receipts_require_finite_nonnegative_numbers(bad):
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["train_gpu_hours"] = bad
    with pytest.raises(ValueError, match="numeric receipt"):
        analyze(cfg, raw)


def test_gpu_hour_aggregate_overflow_rejected():
    cfg = config()
    raw = synthetic(cfg, count=3)
    for row in raw["runs"]:
        if row["family"] == "equal_step":
            row["train_gpu_hours"] = 1.5e308
    with pytest.raises(ValueError, match="GPU-hour sum overflow"):
        analyze(cfg, raw)


@pytest.mark.parametrize("bad", ["", 123, True])
def test_cache_id_must_be_stable_string_or_null(bad):
    cfg = config()
    raw = synthetic(cfg, count=3)
    next(r for r in raw["runs"] if r["arm"] == "KD")["cache_id"] = bad
    with pytest.raises(ValueError, match="cache_id must be"):
        analyze(cfg, raw)


@pytest.mark.parametrize("bad", [float("nan"), "0.01", True])
def test_equal_gpu_hour_tolerance_cannot_be_nonfinite_or_coerced(bad):
    cfg = config()
    cfg["families"]["equal_gpu_hour"]["relative_budget_tolerance"] = bad
    with pytest.raises(ValueError, match="invalid hour budget"):
        analyze(cfg, synthetic(cfg, count=3))



@pytest.mark.parametrize("bad", ["0.9", True, False, None, -0.1, float("inf")])
def test_document_bpb_requires_a_finite_numeric_receipt(bad):
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["documents"][0]["bpb"] = bad
    with pytest.raises(ValueError, match="document BPB must be"):
        analyze(cfg, raw)


def test_run_seed_boolean_does_not_alias_integer_seed():
    cfg = config()
    cfg["seeds"][0] = 1
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["seed"] = True
    with pytest.raises(ValueError, match="run seed must be an integer"):
        analyze(cfg, raw)


@pytest.mark.parametrize("bad", ["0.01", True, None])
def test_minimum_practical_gain_cannot_be_coerced(bad):
    cfg = config()
    cfg["min_gain_bpb"] = bad
    with pytest.raises(ValueError, match="minimum gain must be a numeric"):
        validate_config(cfg)


def test_byte_weighted_means_avoid_spurious_raw_dot_product_overflow():
    cfg = config()
    raw = synthetic(cfg, count=3)
    # Each term 1e307 * 100 bytes exceeds float64 range when 40 documents
    # are aggregated, but the true byte-weighted mean is still finite.
    for row in raw["runs"]:
        if row["arm"] == "CE":
            for doc in row["documents"]:
                doc["bpb"] = 1e307
    out = analyze(cfg, raw)
    contrast = out["families"]["equal_step"]["contrasts"]["KD"]
    assert np.isfinite(contrast["mean_gain_bpb"])
    assert contrast["mean_gain_bpb"] == pytest.approx(1e307)
    assert all(np.isfinite(v["mean_gain_bpb"]) for v in contrast["by_domain_descriptive"].values())
    assert np.isfinite(out["families"]["equal_step"]["contrasts"]["KD"]["descriptive_95pct_bootstrap_ci"]).all()



def test_numeric_numpy_scalars_allowed_without_accepting_string_scores():
    cfg = config()
    raw = synthetic(cfg, count=3)
    raw["runs"][0]["documents"][0]["bpb"] = np.float64(1.1)
    assert analyze(cfg, raw)["look"] == 3



def test_power_vectorized_exact_sign_flip_matches_scalar_seed_test():
    from paired_kd_power import _signflip_p_batch
    rng = np.random.default_rng(876)
    for n in (3, 5, 8):
        data = rng.normal(0.010, 0.009, (13, n))
        data[0, :] = 0.010
        batch = _signflip_p_batch(data, 0.010)
        reference = np.array([paired_permutation(x, 0.010) for x in data])
        np.testing.assert_allclose(batch, reference, rtol=0, atol=0)
