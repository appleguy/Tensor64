"""CPU tests for projection, tail objective, lossy value encodings, and verifier."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import soft_label_cache_audit as sl


SPACE = "student:p1:test-map-sha"


def fixture():
    teacher = np.array([.4, .2, .1, .15, .1, .05])
    projection = np.array([0, 0, 1, -1, 2, 3])
    p, m, excluded = sl.project_p1(teacher, projection, 5)
    return p, m, excluded


def test_p1_collision_and_exclusion_preserved():
    p, m, excluded = fixture()
    assert m == pytest.approx(.85)
    assert excluded == pytest.approx(.15)
    np.testing.assert_allclose(p, [.6/.85, .1/.85, .1/.85, .05/.85, 0])
    assert np.sum(p) == pytest.approx(1)


@pytest.mark.parametrize("bad", [np.array([0, 1]), np.array([0, 0, 1, -2, 2, 3]),
                                   np.array([0, 0, 1, 8, 2, 3])])
def test_invalid_p1_refused(bad):
    with pytest.raises(ValueError):
        sl.project_p1(np.array([.4, .2, .1, .15, .1, .05]), bad, 5)


def test_student_ids_not_teacher_ids_for_kl():
    p = np.array([.4, .6])
    with pytest.raises(ValueError, match="mismatched token-ID spaces"):
        sl.kl_divergence(p, p, exact_space="teacher:token-ids", approx_space=SPACE)
    with pytest.raises(ValueError, match="mismatched token-ID spaces"):
        sl.kl_divergence(p, p, exact_space=SPACE, approx_space="student:p1:other-map")


def test_quantizers_value_error_bounds():
    p = np.array([.61, .21, .05, .018, .002, .0001], dtype=float)
    for kind in sl.QUANTS:
        q, hdr = sl.quantize_probs(p, kind)
        assert q.shape == p.shape and np.all(np.isfinite(q)) and np.all(q >= 0)
        assert hdr in (0, 4, 8)
    assert np.max(abs(sl.quantize_probs(p, "fp16")[0] - p)) < .0005
    assert np.max(abs(sl.quantize_probs(p, "bf16")[0] - p)) < .003
    assert np.max(abs(sl.quantize_probs(p, "int8_log")[0] - p)) < .01
    assert np.max(abs(sl.quantize_probs(p, "uint8_row")[0] - p)) < .003
    assert sl.quantize_probs(p, "int8_linear")[0][-1] == 0


def test_bf16_round_ties_to_even_and_fp16_different():
    a = np.array([1, 1 + 2**-8, 1 + 3*2**-8], dtype=np.float32)
    got = sl._bf16_round(a)
    assert got[0] == 1
    assert got[1] == 1  # halfway to next bfloat16 representable: round to even
    assert got[2] == 1 + 2**-6  # halfway, ties-to-even gives 1.015625


def test_tail_modes_and_kl_finiteness():
    p = np.array([.45, .25, .18, .10, .02])
    s = np.array([.3, .25, .2, .15, .1])
    result = {}
    for mode in sl.MODES:
        rec = sl.make_record(p, 2, "fp16", mode, space=SPACE)
        q = sl.reconstruct(rec, s)
        met = sl.metrics(p, rec, s)
        result[mode] = (q, met)
    assert result["drop"][0].sum() == pytest.approx(.7, abs=.001)
    assert result["drop"][1]["kl"] is None
    assert result["renormalised"][0].sum() == pytest.approx(1)
    assert result["renormalised"][1]["kl"] == float("inf")
    assert result["uniform_residual"][0].sum() == pytest.approx(1, abs=.001)
    assert result["uniform_residual"][1]["kl"] >= 0
    assert result["single_residual_bucket"][0].sum() == pytest.approx(1, abs=.001)
    assert result["single_residual_bucket"][1]["gradient_cosine"] <= 1+1e-12


@pytest.mark.parametrize("quant", ("fp16", "int8_linear", "uint8_row"))
def test_bucket_gradient_agrees_finite_difference(quant):
    p = np.array([.46, .25, .16, .09, .04])
    z = np.array([.3, .9, -.5, .1, -.8])
    rec = sl.make_record(p, 2, quant, "single_residual_bucket", space=SPACE)

    def loss(logits):
        sm = np.exp(logits-logits.max())
        sm /= sm.sum()
        mask = np.ones(len(sm), bool)
        mask[rec["ids"]] = False
        return float(-np.dot(rec["values"], np.log(sm[rec["ids"]]))
                     - rec["tail"]*np.log(sm[mask].sum()))

    sm = np.exp(z-z.max())
    sm /= sm.sum()
    q = sl.reconstruct(rec, sm)
    assert q.sum() == pytest.approx(rec["values"].sum() + rec["tail"])
    ana = q.sum()*sm-q
    for j in range(len(z)):
        a, b = z.copy(), z.copy()
        a[j] += 1e-5
        b[j] -= 1e-5
        assert (loss(a)-loss(b))/2e-5 == pytest.approx(ana[j], abs=1e-7)


def test_storage_exact_layout():
    assert sl.storage_bytes(32, "fp16", 8192) == 136
    assert sl.storage_bytes(32, "bf16", 8192) == 136
    assert sl.storage_bytes(32, "int8_linear", 8192) == 104
    assert sl.storage_bytes(32, "int8_log", 8192) == 112
    assert sl.storage_bytes(32, "uint8_row", 8192) == 108
    assert sl.storage_bytes(32, "fp16", 65537) == 200


def test_verifier_good_record_and_bad_tail_and_bad_ids():
    p = np.array([.55,.20,.10,.08,.07])
    s = np.array([.45,.30,.10,.09,.06])
    rec = sl.make_record(p, 3, "fp16", "uniform_residual", space=SPACE)
    out = sl.verify_record(rec, reference=p, student_probs=s,
                           closure_tol=.002, max_tv=.1, expected_space=SPACE)
    assert out["tv"] < .1
    bad = dict(rec, tail=.45)
    with pytest.raises(ValueError, match="tail disagrees"):
        sl.verify_record(bad, reference=p, student_probs=s, expected_space=SPACE)
    bad = dict(rec, ids=np.array([0,0,2]))
    with pytest.raises(ValueError, match="top-k"):
        sl.verify_record(bad, reference=p, student_probs=s, expected_space=SPACE)
    bad = dict(rec, ids=np.array([1,0,2]))
    with pytest.raises(ValueError, match="top-k"):
        sl.verify_record(bad, reference=p, student_probs=s, expected_space=SPACE)
    with pytest.raises(ValueError, match="ID space"):
        sl.verify_record(rec, reference=p, student_probs=s, expected_space="teacher:vocab")


def test_verifier_full_teacher_reference_checks_m_and_p():
    p, m, excluded = fixture()
    teacher = np.array([.4, .2, .1, .15, .1, .05])
    projection = np.array([0, 0, 1, -1, 2, 3])
    s = np.array([.4, .3, .15, .1, .05])
    rec = sl.make_record(p, 2, "fp16", "single_residual_bucket",
                         space=SPACE, projectable_mass=m)
    result = sl.verify_record(rec, reference=p, student_probs=s,
                              expected_space=SPACE, max_tv=.3,
                              teacher_probs=teacher, projection=projection)
    assert result["projectable_mass_verified"] is True
    assert result["reference_excluded_mass"] == pytest.approx(excluded)
    wrong_mass = dict(rec, projectable_mass=.95)
    with pytest.raises(ValueError, match="projectable mass"):
        sl.verify_record(wrong_mass, reference=p, student_probs=s,
                         expected_space=SPACE, max_tv=.3,
                         teacher_probs=teacher, projection=projection)
    with pytest.raises(ValueError, match="both full teacher"):
        sl.verify_record(rec, reference=p, student_probs=s,
                         expected_space=SPACE, max_tv=.3,
                         teacher_probs=teacher)
    wrong_ref = p.copy(); wrong_ref[:2] += [-.02,.02]
    with pytest.raises(ValueError, match="projection differs"):
        sl.verify_record(rec, reference=wrong_ref, student_probs=s,
                         expected_space=SPACE, max_tv=.3,
                         teacher_probs=teacher, projection=projection)


def test_verifier_detects_quant_distortion():
    p = np.array([.93, .04, .015, .01, .005])
    rec = sl.make_record(p, 3, "int8_linear", "uniform_residual", space=SPACE)
    with pytest.raises(ValueError, match="(closure|reconstruction|variation)"):
        sl.verify_record(rec, reference=p, student_probs=np.ones(5)/5,
                         closure_tol=1e-4, max_tv=.0001, max_top_error=.00001, expected_space=SPACE)


def test_synthetic_calibration_and_projected_mass():
    for top32 in (.74, .95, .998):
        tp, proj, beta = sl.synthetic_teacher(top32, 512)
        p, mass, excluded = sl.project_p1(tp, proj, 512)
        assert 0 < beta < 4
        assert np.sum(p) == pytest.approx(1)
        assert mass + excluded == pytest.approx(1)
        assert np.sort(p)[-32:].sum() == pytest.approx(top32, abs=.02)


def test_cli_verifier_refusal_and_accept(tmp_path):
    p = np.array([.6, .2, .1, .06, .04])
    s = np.ones(5)/5
    rec = sl.make_record(p, 2, "fp16", "uniform_residual", space=SPACE)
    path = tmp_path / "sample.npz"
    np.savez(path, **rec, reference=p, student_probs=s)
    script = Path(sl.__file__)
    cmd = [sys.executable, str(script), "verify", str(path), "--space", SPACE,
           "--max-tv", "0.15"]
    ok = subprocess.run(cmd, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run([sys.executable, str(script), "verify", str(path),
                          "--space", "student:p1:wrong"], capture_output=True, text=True)
    assert bad.returncode != 0
    assert "ID space" in bad.stderr


def test_cli_verifier_renormalised_has_valid_json_infinite_kl(tmp_path):
    p = np.array([.5, .3, .15, .05])
    rec = sl.make_record(p, 2, "fp16", "renormalised", space=SPACE)
    path = tmp_path / "renorm.npz"
    np.savez(path, **rec, reference=p, student_probs=np.ones(4)/4)
    run = subprocess.run(
        [sys.executable, str(Path(sl.__file__)), "verify", str(path),
         "--space", SPACE, "--max-tv", "0.5"],
        capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["kl"] == "INF"


def test_host_top16_recovered_from_stored_top32(tmp_path):
    rows = []
    ids = []
    tails = []
    for exponent in (1.0, 1.7, 2.2):
        w = np.arange(1, 257, dtype=float)**-exponent
        p = w / w.sum()
        idx = np.argsort(-p)[:32]
        ids.append(idx)
        rows.append(p[idx])
        tails.append(1 - p[idx].sum())
    path = tmp_path / "sentinel_fixture.npz"
    np.savez(path, ids=np.array(ids), vals=np.array(rows),
             tail=np.array(tails), mass=np.ones(3),
             s=np.array([7, 71, 191]))
    result = sl.audit(path, vocab=256)["host"]
    k16 = result["measured_coverage_by_k"]["16"]
    k32 = result["measured_coverage_by_k"]["32"]
    assert result["rows"] == 3
    assert k16["median"] == pytest.approx(np.median(np.sum(np.array(rows)[:, :16], axis=1)))
    assert k16["median"] < k32["median"]
    assert {x["rows"] for x in result["coverage_by_student_position"].values()} == {1}
    bounds = result["topk_mass_bounds_from_top32"]
    assert set(bounds) == {"64", "128"}
    for at_k in bounds.values():
        assert all(0 <= x <= 1 for x in at_k["lower_quantiles_p10_p50_p90"])
        assert all(0 <= x <= 1 for x in at_k["upper_quantiles_p10_p50_p90"])
        assert at_k["median_bound_width"] >= 0
    assert len(result["synthetic_tail_completion_stress"]) == 27
    assert all(x["evidence"].startswith("SYNTHETIC-TAIL") for x in result["synthetic_tail_completion_stress"])
    invalid = np.array(ids)
    invalid[0, -1] = invalid[0, 0]
    np.savez(path, ids=invalid, vals=np.array(rows),
             tail=np.array(tails), mass=np.ones(3))
    with pytest.raises(ValueError, match="repeats"):
        sl.audit(path, vocab=256)


def test_top64_bounds_and_three_adversarial_tail_completions():
    raw = np.concatenate((np.linspace(10, 5, 32), np.full(64, .6)))
    p = raw/raw.sum()
    seen, omitted = p[:32], float(p[32:].sum())
    low64, high64 = sl.topk_extension_bounds(seen, omitted, 96, 64)
    low128_error = pytest.raises(ValueError, sl.topk_extension_bounds, seen, omitted, 96, 128)
    assert low128_error is not None
    outcomes = {}
    for shape in ("flat", "frontloaded", "capped_zipf"):
        q = sl.complete_top32_tail(seen, omitted, 96, shape)
        assert q.sum() == pytest.approx(1)
        np.testing.assert_allclose(q[:32], seen)
        assert np.all(np.diff(q) <= 1e-10)
        outcomes[shape] = float(q[:64].sum())
        assert low64-1e-8 <= outcomes[shape] <= high64+1e-8
    assert outcomes["flat"] == pytest.approx(low64, abs=1e-8)
    assert outcomes["frontloaded"] == pytest.approx(high64, abs=1e-6)
    assert outcomes["flat"] < outcomes["capped_zipf"] < outcomes["frontloaded"]


def test_bound_refuses_unsorted_or_impossible_rows():
    top = np.full(32, .029, dtype=float)
    with pytest.raises(ValueError, match="infeasible"):
        sl.topk_extension_bounds(top, .072, 33, 33)
    with pytest.raises(ValueError, match="sorted"):
        bad = top.copy()
        bad[0] = .028
        sl.topk_extension_bounds(bad, .072, 96, 64)
    with pytest.raises(ValueError):
        sl.complete_top32_tail(top, .072, 96, "invented")


def test_synthetic_audit_matrix_small():
    obj = sl.audit(vocab=256)
    assert obj["host"] is None
    assert len(obj["families"]) == 3
    assert len(obj["rows"]) == 3 * 4 * 4 * 5
    assert all(row["size_650m_bytes"] == 650000000 * row["bytes_per_position"] for row in obj["rows"])
