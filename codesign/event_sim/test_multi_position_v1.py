from __future__ import annotations

import pytest

from .multi_position_v1 import (
    acceptance_prefix_outputs,
    loop_work_sweep,
    physical_reference_sweep,
    price_position_batch,
    price_tick_prediction,
    resident_loop_ledger,
    rsp_busy_ticks_per_token,
    rsp_work_per_loop,
)


def test_physical_reference_sweep_matches_preregistration():
    rows = physical_reference_sweep()
    assert len(rows) == 16
    assert rows[0]["batch_rsp_ticks"] == 94_929
    assert rows[0]["rsp_ticks_per_position_band"] == [91_701, 113_778]
    assert rows[1]["rsp_ticks_per_position"] == 85_865
    assert rows[1]["rsp_ticks_per_position_band"] == [81_365, 99_556]
    assert rows[-1]["rsp_ticks_per_position"] == 77_933
    assert rows[-1]["rsp_ticks_per_position_band"] == [72_321, 87_111]
    assert all(row["evidence"] in ("MEASURED-PHYS", "EXTRAPOLATED") for row in rows)


def test_expected_outputs_follow_conditional_prefix_acceptance():
    assert acceptance_prefix_outputs((0.0, 0.0, 0.0)) == 1.0
    assert acceptance_prefix_outputs((1.0, 1.0, 1.0)) == 4.0
    assert acceptance_prefix_outputs((1.0, 0.5, 0.25)) == pytest.approx(2.625)


def test_acceptance_changes_outputs_not_verifier_stage_cost():
    rejected = price_position_batch(base_ticks=100, marginal_ticks=50, positions=3,
                                    acceptance_probabilities=0.0)
    accepted = price_position_batch(base_ticks=100, marginal_ticks=50, positions=3,
                                    acceptance_probabilities=1.0)
    assert rejected["batch_rsp_ticks"] == accepted["batch_rsp_ticks"] == 200
    assert rejected["expected_target_correct_outputs"] == 1
    assert accepted["expected_target_correct_outputs"] == 4
    assert rejected["rsp_ticks_per_expected_output"] == 200
    assert accepted["rsp_ticks_per_expected_output"] == 50


def test_tick_prediction_rsp_window_extraction_and_opt_in_price():
    class FakePrediction:
        token_starts = [0, 100, 200, 300]
        operation_spans = [
            ("rsp", 80, 120, "cross start"),
            ("rsp", 150, 180, "inside"),
            ("cpu", 100, 300, "other resource"),
            ("rsp", 280, 330, "cross stop"),
        ]

    prediction = FakePrediction()
    assert rsp_busy_ticks_per_token(prediction) == 35.0
    row = price_tick_prediction(prediction, 2, acceptance_probabilities=0.5)
    assert row["base_rsp_ticks"] == 35
    assert row["evidence"] == "EXTRAPOLATED"
    assert row["whole_token_wall_ticks"] is None
    assert row["expected_target_correct_outputs"] == 1.75


@pytest.mark.parametrize("probabilities", [(-0.1,), (1.1,), (True,)])
def test_invalid_acceptance_values_fail_closed(probabilities):
    with pytest.raises(ValueError):
        acceptance_prefix_outputs(probabilities)


def test_loop_work_sweep_changes_only_loop_count():
    rows = loop_work_sweep()
    assert [row["loops"] for row in rows] == [1, 2, 3, 4]
    assert [row["counted_rsp_macs_per_token"] for row in rows] == [
        29_360_128, 55_246_848, 81_133_568, 107_020_288
    ]
    assert [row["rsp_work_ticks_point"] for row in rows] == [
        11_397_577, 21_454_099, 31_510_620, 41_567_142
    ]
    assert all(row["evidence"] == "ANALYTIC" for row in rows)


def test_loop_reuse_removes_only_cartridge_traffic():
    common = dict(loops=3, core_weight_bytes=1000, sp_dma_bytes_per_loop=256)
    streamed = resident_loop_ledger(**common, core_lifetime="streamed")
    per_token = resident_loop_ledger(**common, core_lifetime="per_token")
    pinned = resident_loop_ledger(**common, core_lifetime="pinned")
    assert streamed["cartridge_weight_bytes_per_token"] == 3000
    assert per_token["cartridge_weight_bytes_per_token"] == 1000
    assert pinned["cartridge_weight_bytes_per_token"] == 0
    assert pinned["one_time_initial_cartridge_load_bytes"] == 1000
    assert {row["rdram_to_rsp_dma_bytes_per_token"] for row in (streamed, per_token, pinned)} == {768}
    assert {row["rsp_compute_repeats"] for row in (streamed, per_token, pinned)} == {3}
    assert all(row["whole_token_wall_ticks"] is None for row in (streamed, per_token, pinned))


def test_invalid_position_and_loop_inputs_fail_closed():
    with pytest.raises(ValueError):
        price_position_batch(base_ticks=1, marginal_ticks=1, positions=0)
    with pytest.raises(ValueError):
        price_position_batch(base_ticks=1, marginal_ticks=-1, positions=2)
    with pytest.raises(ValueError):
        rsp_work_per_loop(0)
    with pytest.raises(ValueError):
        resident_loop_ledger(loops=2, core_weight_bytes=1,
                             sp_dma_bytes_per_loop=-1, core_lifetime="pinned")
