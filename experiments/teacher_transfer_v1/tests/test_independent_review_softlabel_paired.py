"""Independent SYNTHETIC/TOY adversarial hypotheses, added before fixes.

H01 zero student probabilities must fail closed (not yield NaN/infinite metrics).
H02 zero omitted mass has a legal capped-Zipf completion.
H03 tiny positive mass cannot hide behind a zero top32 boundary.
H04 storage byte accounting requires integral valid dimensions.
H05 top-k quantization cannot silently retain zero probability for all top IDs.
H06 power simulator cannot call fractional document counts a panel.
H07 power simulator rejects nonfinite gains rather than producing invalid receipts.
H08 sensitivity planning should expose a heavy-tailed seed-effect scenario.
H09 P1 collisions must aggregate before top-k (possible refutation).
H10 exact paired sign flips have an attainable n=5 p floor (refutation).
H11 Bonferroni split blocks impossible n=5 discoveries (refutation).
H12 proposed fixed-record storage uses bytes, not bit/GiB confusion (refutation).
H13 fp16 log quantizer retains tiny positive probabilities (refutation).
"""
import math

import numpy as np
import pytest

import soft_label_cache_audit as sl
from paired_kd_analysis import analyze, paired_permutation
from paired_kd_power import simulate
from test_paired_kd_analysis import config, synthetic


def power_cfg():
    return dict(seed_sd_bpb=.008, shared_doc_sd_bpb=.075, seed_doc_sd_bpb=.075)


def power_run(**kw):
    return simulate(config(), scenario=kw.pop("scenario", power_cfg()),
                    trials=100, boot_draws=100, rng_seed=191,
                    gains=kw.pop("gains", (.015,)), doc_counts=kw.pop("doc_counts", (100,)), **kw)


@pytest.mark.parametrize("mode", ["single_residual_bucket", "uniform_residual"])
def test_h01_zero_student_support_rejected(mode):
    p = np.array([.6, .2, .1, .1])
    rec = sl.make_record(p, 1, "fp16", mode)
    with pytest.raises(ValueError, match="strictly positive student"):
        sl.metrics(p, rec, np.array([1., 0., 0., 0.]))


def test_h02_capped_zipf_handles_exact_zero_tail():
    top = np.full(32, 1. / 32)
    full = sl.complete_top32_tail(top, 0., 96, "capped_zipf")
    np.testing.assert_array_equal(full[:32], top)
    np.testing.assert_array_equal(full[32:], np.zeros(64))
    assert full.sum() == pytest.approx(1)


def test_h03_positive_omitted_mass_requires_positive_last_top_id():
    top = np.r_[np.full(31, 1. / 31), 0.]
    with pytest.raises(ValueError, match="infeasible"):
        sl.topk_extension_bounds(top, 1e-6, 96, 64)


@pytest.mark.parametrize("k,vocab", [(3.5, 8192), (True, 8192), (4, 3), (4, 1.5), (4, True)])
def test_h04_storage_bytes_rejects_invalid_dimensions(k, vocab):
    with pytest.raises(ValueError, match="dimensions"):
        sl.storage_bytes(k, "fp16", vocab)


def test_h05_all_zero_retained_topk_fails_verification():
    p = np.full(2048, 1. / 2048)
    rec = sl.make_record(p, 32, "int8_linear", "uniform_residual")
    assert not np.any(rec["values"])  # SYNTHETIC/TOY collapse at 8-bit linear
    with pytest.raises(ValueError, match="zero retained"):
        sl.verify_record(rec, reference=p, student_probs=p,
                         expected_space="student:p1:test",
                         closure_tol=.02, max_tv=.05, max_top_error=.002)


def test_h06_fractional_document_count_rejected():
    with pytest.raises(ValueError, match="document counts.*integers"):
        power_run(doc_counts=(1024.5,))


@pytest.mark.parametrize("gain", [float("nan"), float("inf"), -float("inf")])
def test_h07_nonfinite_effect_rejected(gain):
    with pytest.raises(ValueError, match="finite.*gains"):
        power_run(gains=(gain,))


def test_h08_heavy_tail_sensitivity_is_not_ignored():
    heavy = power_run(scenario={**power_cfg(), "seed_effect_distribution": "student_t3"})
    gauss = power_run(scenario={**power_cfg(), "seed_effect_distribution": "gaussian"})
    assert heavy["scenario"]["seed_effect_distribution"] == "student_t3"
    assert heavy["results"] != gauss["results"]
    assert all(math.isfinite(row["cumulative_power"]) for row in heavy["results"])


def test_h09_p1_projection_collapses_collisions_before_topk():
    teacher = [.4, .3, .2, .1]
    p, m, excluded = sl.project_p1(teacher, [0, 1, 0, -1], 3)
    np.testing.assert_allclose(p, [.6 / .9, .3 / .9, 0.])
    assert m == pytest.approx(.9)
    assert excluded == pytest.approx(.1)
    rec = sl.make_record(p, 1, "fp16", "single_residual_bucket")
    assert rec["ids"].tolist() == [0]


def test_h10_signflip_exact_five_seed_floor():
    positive = np.full(5, .012)
    assert paired_permutation(positive, .01) == pytest.approx(1 / 32)
    assert paired_permutation(np.full(5, .01), .01) == pytest.approx(1)


def test_h11_two_confirmatory_arms_can_never_pass_five_seed_look():
    cfg = config()
    cfg["kd_arms"] = ["KD", "KD_B"]
    cfg["confirmatory_contrasts"] = [
        {"family": "equal_step", "arm": arm, "alpha_weight": .5}
        for arm in cfg["kd_arms"]]
    out = analyze(cfg, synthetic(cfg, count=5, gain=.08))
    assert all(out["families"]["equal_step"]["contrasts"][arm]["verdict"] == "INCONCLUSIVE"
               for arm in cfg["kd_arms"])


def test_h12_record_storage_is_decimal_bytes_not_gib():
    assert sl.storage_bytes(32, "fp16", 8192) == 136
    assert sl.storage_bytes(32, "int8_log", 8192) == 112
    assert sl.storage_bytes(32, "uint8_row", 8192) == 108
    assert sl.storage_bytes(32, "fp16", 65537) == 200
    assert 650_000_000 * sl.storage_bytes(32, "fp16", 8192) == 88_400_000_000


def test_h13_fp16_log_quant_tiny_prob_stays_positive():
    rounded, overhead = sl.quantize_probs(np.array([1e-300, .2]), "fp16")
    assert overhead == 0
    assert np.isfinite(rounded).all()
    assert np.all(rounded > 0)
