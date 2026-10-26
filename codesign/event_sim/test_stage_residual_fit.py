from collections import defaultdict

import pytest

from codesign.event_sim.calibration import Instruction
from codesign.event_sim.capacity import run_dense
from codesign.event_sim.stage_residual_fit import (
    EXCLUSIVE_STAGE_RESIDUAL_MS,
    HOLDOUT_WIDTHS,
    TRAIN_WIDTHS,
    apply_stage_residual_fit,
    fit_one_stage,
    fit_report,
    predict_stage_residuals,
)


def test_fit_selects_stage_models_on_training_widths_and_checks_true_holdouts():
    assert fit_one_stage("act")["kind"] == "step_4k"
    assert fit_one_stage("epilogue")["kind"] == "linear"
    assert fit_one_stage("quant")["kind"] == "linear"

    report = fit_report()
    assert report["training_widths"] == TRAIN_WIDTHS
    assert report["holdout_widths"] == HOLDOUT_WIDTHS
    assert 960 not in TRAIN_WIDTHS and 1152 not in TRAIN_WIDTHS
    assert len(report["stage_rows"]) == 14
    for row in report["stage_rows"]:
        models = row["model"]["candidate_sse_ms2"]
        assert set(models) == {"fixed", "linear", "step_4k"}
        assert row["model"]["sse_ms2"] == pytest.approx(
            models[row["model"]["kind"]]
        )
    assert report["validation"][960]["stage_sum_error_ms"] == pytest.approx(0.218883, abs=1e-6)
    assert report["validation"][1152]["stage_sum_error_ms"] == pytest.approx(-1.709394, abs=1e-6)
    assert report["validation"][960]["cpu_busy_error_ms"] == pytest.approx(0.421086, abs=1e-6)
    assert report["validation"][1152]["cpu_busy_error_ms"] == pytest.approx(-1.800557, abs=1e-6)


def test_stage_residual_predictions_are_scoped_to_supported_width_domain():
    assert set(predict_stage_residuals(1216)) == set(EXCLUSIVE_STAGE_RESIDUAL_MS)
    with pytest.raises(ValueError, match="supports only g5l2"):
        predict_stage_residuals(1408)
    with pytest.raises(ValueError, match="supports only g5l2"):
        predict_stage_residuals(1200)


def _program_fixture():
    program = []
    ordinal = 0
    for token in range(4):
        program.append(Instruction("TOKEN_BEG", token, 0, "", ordinal))
        ordinal += 1
        for stage_id, stage in enumerate(sorted(EXCLUSIVE_STAGE_RESIDUAL_MS)):
            program.append(Instruction("STAGE_BEG", stage_id, 0, stage,
                                       ordinal, "cpu_unattributed_gaps"))
            ordinal += 1
            program.append(Instruction("WORK", 0, 1_000_000, stage, ordinal,
                                       "stage_cpu"))
            ordinal += 1
            program.append(Instruction("WORK", 1, 500_000, stage, ordinal,
                                       "stage_cpu"))
            ordinal += 1
            program.append(Instruction("STAGE_END", stage_id, 1, stage,
                                       ordinal, "stage_cpu"))
            ordinal += 1
        program.append(Instruction("TOKEN_END", token, 0, "", ordinal))
        ordinal += 1
    return program


def _stage_cpu_totals(program):
    totals = defaultdict(int)
    token = None
    active_stage = None
    for ins in program:
        if ins.kind == "TOKEN_BEG":
            token = ins.arg
        if ins.kind == "STAGE_BEG":
            active_stage = ins.detail
        if active_stage is not None and ins.category == "stage_cpu":
            totals[(token, active_stage)] += ins.delay
        if ins.kind == "STAGE_END":
            active_stage = None
    return totals


def test_application_changes_only_exclusive_stage_work_by_fitted_ticks():
    original = _program_fixture()
    before = _stage_cpu_totals(original)
    adjusted, metadata = apply_stage_residual_fit(original, 1216)
    after = _stage_cpu_totals(adjusted)
    expected = metadata["stage_adjustment_ticks_per_token"]

    for token in metadata["tokens_adjusted"]:
        for stage in EXCLUSIVE_STAGE_RESIDUAL_MS:
            assert after[(token, stage)] - before[(token, stage)] == expected[stage]

    assert [ins.delay for ins in adjusted if ins.category != "stage_cpu"] == [
        ins.delay for ins in original if ins.category != "stage_cpu"
    ]


def test_capacity_fit_is_opt_in_and_rejects_other_source_paths():
    baseline = run_dense(5, 2, 1216, 1.0, "p5_steady")
    assert "cpu_stage_residual_fit" not in baseline

    fitted = run_dense(
        5, 2, 1216, 1.0, "p5_steady", apply_cpu_stage_residual_fit=True
    )
    assert fitted["cpu_stage_residual_fit"]["width"] == 1216
    assert fitted["cpu_stage_residual_fit"]["tokens_adjusted"] == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="only for g5l2 p5_steady"):
        run_dense(5, 2, 1216, 1.0, "p5_sd8_hold_steady",
                  apply_cpu_stage_residual_fit=True)
