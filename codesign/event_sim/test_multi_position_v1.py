from __future__ import annotations

import pytest

from .multi_position_v1 import (
    acceptance_prefix_outputs,
    champion_io_price,
    champion_io_sweep,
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


@pytest.mark.parametrize(
    ("routes", "grouped_experts", "no_regroup_experts"),
    [
        ([[0] * 10, [0] * 10], 4_953_600, 9_907_200),
        ([[0] * 10, [1] * 10], 9_907_200, 9_907_200),
    ],
)
def test_champion_io_uses_per_layer_expert_union_or_repeated_banks(
        routes, grouped_experts, no_regroup_experts):
    row = champion_io_price(2, routes_by_position=routes)
    pi = row["PI_bytes"]
    assert pi["routed_experts_grouped_union"] == grouped_experts
    assert pi["routed_experts_no_regroup"] == no_regroup_experts
    assert pi["input_rows_per_position"] == 544
    assert pi["grouped_union_total"] == 9_841_152 + grouped_experts + 544
    assert pi["no_regroup_total"] == 9_841_152 + no_regroup_experts + 544
    assert row["Engram_SD"]["sector_reads"] == 16
    assert row["Engram_SD"]["bytes"] == 8_192
    assert row["Engram_SD"]["service_ticks"] == 693_800


def test_champion_io_expected_union_and_resident_head_accounting():
    expected = champion_io_price(2)
    assert expected["expected_or_observed_union_experts_by_layer"] == pytest.approx([1.9] * 10)
    assert expected["PI_bytes"]["routed_experts_grouped_union"] == 9_411_840
    assert expected["PI_bytes"]["grouped_union_total"] == 19_253_536

    streamed = champion_io_price(1)
    resident = champion_io_price(1, rank_head_resident=True)
    assert streamed["PI_bytes"]["rank128_head_once"] == 1_089_792
    assert resident["PI_bytes"]["rank128_head_once"] == 0
    assert streamed["PI_bytes"]["grouped_union_total"] - resident["PI_bytes"]["grouped_union_total"] == 1_089_792


def test_champion_io_sweep_exposes_sd_pi_crossovers_and_small_m_margin():
    sweep = champion_io_sweep()
    assert sweep["first_M_SD_service_at_least_grouped_PI_service"] == {
        "pipeline_rate_streamed_head": 688,
        "pipeline_rate_resident_head": 676,
        "fast_PI_sensitivity_streamed_head": 414,
        "fast_PI_sensitivity_resident_head": 406,
        "no_regroup": None,
    }
    assert [row["positions_M"] for row in sweep["rows"]] == list(range(1, 17))
    assert not any(row["sd_ge_pi_service"]["grouped_union"] for row in sweep["rows"])


@pytest.mark.parametrize(
    "routes",
    [
        [[0] * 10],
        [[0] * 9, [0] * 10],
        [[0] * 9 + [10], [0] * 10],
    ],
)
def test_champion_io_rejects_malformed_expert_routes(routes):
    with pytest.raises(ValueError):
        champion_io_price(2, routes_by_position=routes)
