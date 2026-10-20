import json
import copy
from pathlib import Path

from codesign.tools.capacity_candidates_v1 import (
    LABEL,
    candidate_geometry,
    evaluate_candidate,
    generate_candidates,
    q2_bytes,
    q4_bytes,
    q8_bytes,
    _stream_counts,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_FIELDS = {
    "d_model", "n_heads", "n_kv_heads", "n_physical_layers", "loops",
    "loops_per_group", "shared_ffn_hidden", "use_moe", "num_experts",
    "expert_ffn_hidden", "top_k", "route_mode", "moe_route_source",
    "core_resident", "n_groups", "engram_v2", "head_rank",
}


def _candidate(candidates, candidate_id):
    return next(row for row in candidates if row["id"] == candidate_id)


def test_packed_weight_storage_conventions():
    assert q4_bytes(64) == 34
    assert q4_bytes(65) == 37
    assert q8_bytes(64) == 66
    assert q2_bytes(64) == 18


def test_generated_configs_are_direct_t64cs_fields():
    candidates = generate_candidates()
    assert len(candidates) >= 500
    assert all(set(row["config"]) == CONFIG_FIELDS for row in candidates)
    r1 = _candidate(candidates, "R1_ffn2048")["config"]
    assert r1["shared_ffn_hidden"] == 2048
    assert r1["engram_v2"]["rows"] == [147456, 245760]


def test_pingpong_and_int2_expert_scenarios_are_explicit():
    candidates = generate_candidates()
    pingpong = _candidate(candidates, "stream_f2048_per_layer_int4_pingpong")
    assert pingpong["config"]["core_resident"] is False
    assert pingpong["config"]["n_groups"] == 2
    assert pingpong["config"]["loops_per_group"] == [3, 3]
    assert pingpong["extensions"]["streamed_ffn"]["reuse_count"] == 6

    moe = _candidate(candidates, "moe_e128_f512_k1_prev_token_held_int2")
    assert moe["config"]["moe_route_source"] == "prev_token"
    assert moe["extensions"]["moe_source_semantics"] == "prev_token"
    assert moe["weight_formats"]["experts"] == "INT2"
    assert "INT2 QAT/runtime/kernel" in moe["needs_trainer_work"]


def test_lora_params_and_macs_per_loop_match_low_rank_shapes():
    candidate = {
        "id": "lora_test",
        "family": "per_loop_lora",
        "config": {
            "d_model": 512, "n_heads": 8, "n_kv_heads": 2,
            "n_physical_layers": 3, "loops": 4, "loops_per_group": None,
            "shared_ffn_hidden": 1024, "use_moe": False, "num_experts": 32,
            "expert_ffn_hidden": 384, "top_k": 1, "route_mode": "per_step",
            "moe_route_source": "current", "core_resident": True, "n_groups": 1,
            "engram_v2": None, "head_rank": None,
        },
        "extensions": {"per_loop_lora_rank": 4},
    }
    geometry = candidate_geometry(candidate)
    expected = 3 * 4 * (7 * 512 + 3 * 1024)
    assert geometry["lora_params_per_loop"] == expected
    assert geometry["lora_macs_per_loop"] == expected
    assert geometry["lora_params"] == expected * 4


def test_generated_physical_fit_gates_and_per_candidate_memory_rows():
    result_dir = ROOT / "codesign/results/capacity-candidates-v1"
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    predictions = json.loads((result_dir / "predictions.json").read_text())

    assert calibration["label"] == LABEL
    assert calibration["in_sample_reproduction"]["within_1pct"]
    assert abs(calibration["in_sample_reproduction"]["residual_pct"]) < 1.0
    assert len(stream_fit["leave_one_out"]) == 3
    assert all(abs(row["residual_pct"]) <= 1.0 for row in stream_fit["leave_one_out"])

    rows = {row["id"]: row for row in predictions["results"]}
    pingpong = rows["stream_f2048_per_layer_int4_pingpong"]
    assert pingpong["model_label"] == LABEL
    assert pingpong["memory"]["stream_prefetch_bank_count"] in (0, 1)
    assert pingpong["memory"]["stream_buffer_bank_count"] in (1, 2)
    assert pingpong["memory"]["stream_double_buffer_fits"] is (
        pingpong["memory"]["stream_buffer_bank_count"] == 2
    )
    assert pingpong["memory"]["rdram_feasible"] is (
        pingpong["memory"]["rdram_highwater_bytes"] <= pingpong["memory"]["rdram_safety_limit_bytes"]
    )
    assert rows["R0"]["memory"]["rdram_highwater_bytes"] == 6_498_368
    assert rows["R0"]["compute"]["stage_ms_per_token"]["gemv"]["evidence_label"] == LABEL
    assert (result_dir / "candidate_rows.md").is_file()


def test_frozen_split_and_batch_k_ranges_are_reported():
    predictions = json.loads((ROOT / "codesign/results/capacity-candidates-v1/predictions.json").read_text())
    split = next(row for row in predictions["results"] if row["id"] == "R0_cpu_rsp_1_16")
    assert split["compute"]["scenario_rate_mmac_s"] == {
        "median": 125, "lo80": 100, "hi80": 145, "cpu_gemv_mmac_s_prior": [9, 13]
    }
    batch_k = predictions["speculative_batch_k"]
    assert {(row["k"], row["kernel_rate_mmac_s"]) for row in batch_k} >= {
        (2, 160), (4, 205), (8, 245)
    }
    assert {row["acceptance_rate"] for row in batch_k} == {0.3, 0.5, 0.7, 0.9}
    assert all("lo80_ms_per_accepted_token" in row and "hi80_ms_per_accepted_token" in row for row in batch_k)


def test_sd_random_read_primitive_is_charged_synchronously():
    result_dir = ROOT / "codesign/results/capacity-candidates-v1"
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    candidate = copy.deepcopy(_candidate(generate_candidates(), "sd_topic_bank_512mb_catalog"))
    without_reads = evaluate_candidate(candidate, calibration, stream_fit)
    candidate["extensions"]["sd_random_reads_per_token"] = 1
    one_read = evaluate_candidate(candidate, calibration, stream_fit)
    assert abs(one_read["compute"]["ms_per_token"] - without_reads["compute"]["ms_per_token"] - 0.889) < 1e-9
    assert one_read["memory"]["sd_random_read_bytes_per_token"] == 512
    assert one_read["compute"]["stage_ms_per_token"]["sd_random_read"]["evidence_label"].startswith("MEASURED-PHYS")


def test_family_a_sd_engram_capacity_and_measured_read_profiles():
    result_dir = ROOT / "codesign/results/capacity-candidates-v1"
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    candidates = generate_candidates()
    random_row = _candidate(candidates, "A_engram_sd_14x")
    clustered = _candidate(candidates, "A_engram_sd_14x_clustered")
    table_params = sum(random_row["config"]["engram_v2"]["rows"]) * 4 * 64
    table_bytes = table_params * .53125
    assert table_bytes == 499_122_176
    assert table_bytes <= 512_000_000

    random_eval = evaluate_candidate(random_row, calibration, stream_fit)
    cluster_eval = evaluate_candidate(clustered, calibration, stream_fit)
    assert random_eval["memory"]["sd_engram_table_bytes"] == table_bytes
    assert random_eval["memory"]["engram_storage"] == "sd"
    assert random_eval["memory"]["sd_bytes"] == table_bytes
    assert random_eval["memory"]["sc64_payload_bytes"] < 8_000_000
    assert random_eval["compute"]["pi_bytes_per_token"] == 0
    assert random_eval["memory"]["sd_random_read_ms_per_token"] == 6.93
    assert random_eval["compute"]["stage_ms_per_token"]["engram"]["ms"] == 8.070
    assert cluster_eval["memory"]["sd_random_read_ms_per_token"] == .98
    assert clustered["scenario"].startswith("ANALYTIC-SCENARIO")
    assert "locality-preserving Engram hashing" in clustered["needs_trainer_work"]
    assert not cluster_eval["trainer_ready"]


def test_moe_uses_fitted_stream_cost_and_route_specific_rdram_banks():
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    candidates = generate_candidates()
    prev = evaluate_candidate(_candidate(candidates, "C_moe_e4_f512_s512_prev_token_engram_6x_sd"), calibration, stream_fit)
    at_layer = evaluate_candidate(_candidate(candidates, "C_moe_e4_f512_s512_at_layer_engram_6x_sd"), calibration, stream_fit)
    assert prev["expert_stream_model"]["n_calls"] == 3 * 4
    assert prev["expert_stream_model"]["params"] == 3 * 4 * 3 * 512 * 512
    assert prev["compute"]["stage_ms_per_token"]["expert_stream_cpu"]["evidence_label"].startswith("SIM-EXTRAP")
    assert prev["memory"]["expert_rdram_bank_bytes"] == 2 * at_layer["memory"]["expert_rdram_bank_bytes"]
    assert prev["compute"]["pi_bytes_per_token"] == at_layer["compute"]["pi_bytes_per_token"]
    assert abs(prev["expert_stream_model"]["sd_pi_occupancy_ms"] - 6.93) < 1e-9

    refetch_candidate = copy.deepcopy(_candidate(candidates, "moe_e8_f512_k1_prev_token_held_int4"))
    refetch_candidate["extensions"]["expert_held_across_loops"] = False
    refetch = evaluate_candidate(refetch_candidate, calibration, stream_fit)
    one = 3 * 512 * 512 * .53125
    assert refetch["memory"]["expert_rdram_bank_bytes"] == 2 * one


def test_stream_generalization_and_negative_setup_are_clamped_for_predictions():
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    assert _stream_counts(512, 2, d=256)["gemv"] == 2 * 3 * 256 * 512
    candidate = _candidate(generate_candidates(), "stream_f512_per_pass_int4_pingpong")
    row = evaluate_candidate(candidate, calibration, stream_fit)
    assert stream_fit["per_transfer_setup_ms_fit"] < 0
    assert row["stream_model"]["setup_ms_used_for_prediction"] == 0
    assert row["stream_model"]["fitted_setup_ms_clamped"] is True
