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
    _core_stream_schedule,
    _moe_prefetch_schedule,
    PWD5_B_PER_MS,
    stage_counts,
    _config,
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
    frozen = evaluate_candidate(_candidate(candidates, "C_moe_e4_f512_s512_prev_token_engram_6x_sd"),
                                calibration, stream_fit, sim_version="v2.2")
    assert prev["expert_stream_model"]["n_calls"] == 3 * 4
    assert prev["expert_stream_model"]["params"] == 3 * 4 * 3 * 512 * 512
    assert "expert_stream_cpu" not in prev["compute"]["stage_ms_per_token"]   # v2.3: SOL5 count model, no stream-fit CPU term
    assert prev["compute"]["stage_ms_per_token"]["expert_ffn_other"]["evidence_label"].startswith("SIM-EXTRAP")
    assert frozen["compute"]["stage_ms_per_token"]["expert_stream_cpu"]["evidence_label"].startswith("SIM-EXTRAP")
    # v2.3: prev-token prefetch refills the per-layer slot in place (no second live bank); v2.2 doubled it
    assert prev["memory"]["expert_rdram_bank_bytes"] == at_layer["memory"]["expert_rdram_bank_bytes"]
    assert frozen["memory"]["expert_rdram_bank_bytes"] == 2 * at_layer["memory"]["expert_rdram_bank_bytes"]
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


def test_core_stream_group_depth1_reproduces_b24_exposed_wait():
    layer_bytes, layer_pass = 1_131_008, 34.1
    xfer = layer_bytes / PWD5_B_PER_MS
    sched = _core_stream_schedule(3, [2, 2], layer_bytes, layer_pass, 35.0)
    expected = 2 * (xfer + 2 * (xfer - layer_pass))
    assert abs(sched["exposed_wait_ms"] - expected) / expected < 0.03
    assert abs(expected - 2 * (76.6 + 2 * 41.7)) / expected < 0.03   # matches the measured boundaries


def test_core_stream_ring_never_overlaps_dma_or_overwrites_a_live_slot():
    for spare in (0, 1, 2):
        sched = _core_stream_schedule(2, [2, 2, 2], 1_131_008, 34.1, 35.0, policy="ring", spare_slots=spare)
        # one DMA in flight: no negative idle gaps and busy time cannot exceed the token window
        assert all(g >= -1e-9 for g in sched["pi_idle_gaps_ms"])
        assert sched["pi_busy_ms"] <= sched["token_ms"] + sched["transfer_ms"]
        assert sched["slots"] == 2 + spare
    # slot hazard: with slots == layers_per_group a load cannot start before the previous occupant's last pass
    tight = _core_stream_schedule(2, [2, 2, 2], 1_131_008, 34.1, 35.0, policy="ring", spare_slots=0)
    roomy = _core_stream_schedule(2, [2, 2, 2], 1_131_008, 34.1, 35.0, policy="ring", spare_slots=1)
    assert roomy["exposed_wait_ms"] <= tight["exposed_wait_ms"] + 1e-9


def test_moe_branches_reduce_to_dense_counts_when_top_k_is_zero():
    cfg = _config(shared_ffn_hidden=512, use_moe=True, num_experts=8, expert_ffn_hidden=512, top_k=0)
    dense = stage_counts(cfg)
    same = stage_counts(cfg, ffn_branches=[512] + [512] * int(cfg["top_k"]))
    assert dense == same
    plus_one = stage_counts(cfg, ffn_branches=[512, 512])
    passes = dense["passes"]
    assert plus_one["mac"] - dense["mac"] == passes * 3 * 512 * 512
    assert plus_one["act_swiglu_elems"] - dense["act_swiglu_elems"] == passes * 512
    assert plus_one["act_resid_elems"] - dense["act_resid_elems"] == passes * 512


def test_moe_prefetch_event_model_cold_first_token_and_serial_top2():
    # one fetch per layer, T = 28.3 ms hidden behind head+layers: only token 0 waits (cold fence at token start)
    one = _moe_prefetch_schedule(3, 4, 28.3, 1, 34.1, 35.0, 0.95, gen_tokens=3)
    assert abs(one["exposed_wait_ms_per_token"] - 28.3 / 3) < 0.1
    # two fetches per layer issue back to back: the second fences the first (exposed ~ one fetch per layer)
    two = _moe_prefetch_schedule(3, 4, 14.15, 2, 34.1, 35.0, 0.95, gen_tokens=3)
    assert two["exposed_wait_ms_per_token"] > one["exposed_wait_ms_per_token"] + 20


def _eval_all(ids, sim_version=None):
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    cands = generate_candidates()
    return {i: evaluate_candidate(_candidate(cands, i), calibration, stream_fit) for i in ids}


def test_ring_cr_and_cr_variants_exist_with_expected_extensions():
    cands = generate_candidates()
    ids = {c["id"] for c in cands}
    d_base = [c for c in cands if c["family"] == "family_D_streamed_core" and not c["id"].endswith("_ring_cr")]
    assert d_base and all(c["id"] + "_ring_cr" in ids for c in d_base)
    v = _candidate(cands, "D_pingpong_g2_2_f1024_engram_6x_sd_ring_cr")
    o = _candidate(cands, "D_pingpong_g2_2_f1024_engram_6x_sd")
    assert {k: v["extensions"][k] for k in ("core_stream_policy", "core_spare_slots", "cache_maintenance", "cpu_read_range_bytes")} == {
        "core_stream_policy": "ring", "core_spare_slots": 1, "cache_maintenance": "cpu_read_ranges", "cpu_read_range_bytes": 8192}
    assert "core_stream_policy" not in o["extensions"] and v["config"] == o["config"]
    assert "D_pingpong_g2_2_f1024_engram_6x_sd_stream_per_pass_f512_ring_cr" in ids
    c_prev = [c for c in cands if c["family"] == "family_C_moe_engram" and c["extensions"].get("moe_source_semantics") == "prev_token"
              and not c["id"].endswith("_cr")]
    assert c_prev and all(c["id"] + "_cr" in ids for c in c_prev)
    cv = _candidate(cands, "C_moe_e4_f512_s512_prev_token_engram_6x_sd_cr")
    assert cv["extensions"]["cache_maintenance"] == "cpu_read_ranges" and cv["extensions"]["cpu_read_range_bytes"] == 0
    assert not any(c["id"].endswith("_cr") for c in cands if c["extensions"].get("moe_source_semantics") == "at_layer")


def test_ring_rdram_counts_layer_slots_for_x5_v3_geometry():
    base_id = "D_pingpong_g2_2_f1024_engram_6x_sd"
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    cands = generate_candidates()
    depth1 = copy.deepcopy(_candidate(cands, base_id))
    ring = copy.deepcopy(_candidate(cands, base_id + "_ring_cr"))
    # pin the X5 v3 geometry: 3 layers/group, 1,131,008 B per layer
    for c in (depth1, ring):
        c["extensions"]["core_layer_bytes"] = 1_131_008
    d1 = evaluate_candidate(depth1, calibration, stream_fit)
    rg = evaluate_candidate(ring, calibration, stream_fit)
    layers = 3
    head_bytes = rg["memory"]["rdram_components"]["resident_weight_image_or_head_and_core_banks"] - (layers + 1) * 1_131_008
    d1_head = d1["memory"]["rdram_components"]["resident_weight_image_or_head_and_core_banks"] - d1["memory"]["stream_buffer_bank_count"] * d1["memory"]["stream_core_bank_bytes"]
    assert head_bytes == d1_head and head_bytes > 0
    assert rg["memory"]["stream_buffer_bank_count"] == layers + 1 and rg["memory"]["stream_buffer_unit"] == "layer_slot"
    assert rg["memory"]["stream_double_buffer_fits"] is True
    for k in ("system_and_unattributed_base", "scratch_delta", "kv_delta", "engram_rdram_workspace",
              "streamed_ffn_buffer", "expert_route_banks"):
        assert rg["memory"]["rdram_components"][k] == d1["memory"]["rdram_components"][k]
    # the X5 v3 ring is genuinely faster than depth-1 + hit-ops in SIM
    assert rg["compute"]["ms_per_token"] < d1["compute"]["ms_per_token"] - 200


def test_depth1_and_legacy_rows_are_unchanged_by_v3_changes():
    rows = _eval_all(["D_pingpong_g2_2_f1024_engram_6x_sd", "C_moe_e4_f512_s512_prev_token_engram_6x_sd"])
    d = rows["D_pingpong_g2_2_f1024_engram_6x_sd"]
    c = rows["C_moe_e4_f512_s512_prev_token_engram_6x_sd"]
    # pinned from the pre-change code (2026-10-19)
    assert d["compute"]["ms_per_token"] == 891.052798453429
    assert d["memory"]["rdram_highwater_bytes"] == 6_824_704
    assert d["memory"]["stream_buffer_bank_count"] == 1 and "stream_buffer_unit" not in d["memory"]
    assert c["compute"]["ms_per_token"] == 476.98956364168515
    assert c["memory"]["rdram_highwater_bytes"] == 6_501_632


def _cal_fit():
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    return calibration, stream_fit


def test_three_group_two_layer_ring_fits_three_slots_under_strict_rdram():
    from codesign.tools.capacity_candidates_v1 import RDRAM_LIMIT
    cal, fit = _cal_fit()
    cands = generate_candidates()
    g3 = _candidate(cands, "D_pingpong_g2_2_2_f1024_engram_6x_sd_ring_cr")
    assert g3["config"]["n_groups"] == 3 and g3["config"]["n_physical_layers"] == 2
    assert g3["config"]["loops_per_group"] == [2, 2, 2]
    g2 = _candidate(cands, "D_pingpong_g2_2_f1024_engram_6x_sd_ring_cr")
    r3, r2 = evaluate_candidate(g3, cal, fit), evaluate_candidate(g2, cal, fit)
    # same 6 physical layers; the 3x2 ring needs 3 slots, the 2x3 ring 4
    assert r3["parameters"]["unique_total"] == r2["parameters"]["unique_total"]
    assert r3["memory"]["stream_buffer_bank_count"] == 3 and r2["memory"]["stream_buffer_bank_count"] == 4
    assert r3["memory"]["rdram_feasible"] and r3["memory"]["rdram_highwater_bytes"] <= RDRAM_LIMIT
    assert not r2["memory"]["rdram_feasible"] and r2["memory"]["stretch_feasible"]
    assert r2["memory"]["rdram_overshoot_bytes"] == r2["memory"]["rdram_highwater_bytes"] - RDRAM_LIMIT


def test_stretch_tier_admits_up_to_ten_percent_and_keeps_strict_frontier():
    from codesign.tools.capacity_candidates_v1 import (RDRAM_LIMIT, SC64_BYTES, STRETCH_FRACTION, _mem_ok,
                                                       pareto_int4)
    def row(rdram, sc64, ms=500.0, uniq=1):
        m = {"rdram_feasible": rdram <= RDRAM_LIMIT, "sc64_feasible": sc64 <= SC64_BYTES,
             "stretch_feasible": rdram <= RDRAM_LIMIT * (1 + STRETCH_FRACTION) and sc64 <= SC64_BYTES * (1 + STRETCH_FRACTION)}
        return {"id": f"r{rdram}_{sc64}", "memory": m, "weight_formats": {"resident": "INT4"},
                "compute": {"ms_per_token": ms, "stage_ms_per_token": {}}, "parameters": {"unique_total": uniq}}
    strict = row(RDRAM_LIMIT, SC64_BYTES, ms=400.0, uniq=10)
    stretch = row(int(RDRAM_LIMIT * 1.09), SC64_BYTES, ms=450.0, uniq=20)
    over = row(int(RDRAM_LIMIT * 1.11), SC64_BYTES, ms=450.0, uniq=30)
    assert _mem_ok(strict) and not _mem_ok(stretch) and _mem_ok(stretch, stretch=True) and not _mem_ok(over, stretch=True)
    rows = [strict, stretch, over]
    assert [r["id"] for r in pareto_int4(rows, 667)] == [strict["id"]]
    assert [r["id"] for r in pareto_int4(rows, 667, stretch=True)] == [strict["id"], stretch["id"]]


def test_in_sample_correction_is_family_specific_and_labelled():
    from codesign.tools.capacity_candidates_v1 import (MOE_INSAMPLE_FACTOR, RING_WAIT_INSAMPLE_FACTOR,
                                                       in_sample_correction, stretch_recovery)
    cal, fit = _cal_fit()
    cands = generate_candidates()
    moe = evaluate_candidate(_candidate(cands, "C_moe_e32_f512_s512_prev_token_engram_6x_sd_cr"), cal, fit)
    ring = evaluate_candidate(_candidate(cands, "D_pingpong_g2_2_2_f1024_engram_6x_sd_ring_cr"), cal, fit)
    depth1 = evaluate_candidate(_candidate(cands, "D_pingpong_g2_2_f1024_engram_6x_sd"), cal, fit)
    cm, cr = in_sample_correction(moe), in_sample_correction(ring)
    assert abs(MOE_INSAMPLE_FACTOR - 534.8 / 499.1) < 1e-12
    assert abs(cm["ms"] - moe["compute"]["ms_per_token"] * MOE_INSAMPLE_FACTOR) < 1e-9 and "IN-SAMPLE" in cm["label"]
    wait = ring["compute"]["stage_ms_per_token"]["core_pi_wait"]["ms"]
    assert wait > 0 and abs(cr["ms"] - (ring["compute"]["ms_per_token"] - wait * (1 - RING_WAIT_INSAMPLE_FACTOR))) < 1e-9
    assert in_sample_correction(depth1) is None
    # recovery text names the overshoot and a detune that frees it
    g2 = evaluate_candidate(_candidate(cands, "D_pingpong_g2_2_f1024_engram_6x_sd_ring_cr"), cal, fit)
    text = stretch_recovery(g2)
    assert f"RDRAM +{g2['memory']['rdram_overshoot_bytes']:,} B" in text and "detune shared FFN -" in text
    assert "2 layers/group" in text and stretch_recovery(ring) == "none"


def test_multi_group_moe_fails_closed():
    import pytest
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    cfg = _config(use_moe=True, n_groups=5, n_physical_layers=2, loops=2, loops_per_group=[2] * 5, core_resident=False,
                  shared_ffn_hidden=704, num_experts=10, expert_ffn_hidden=640, top_k=1, route_mode="per_layer",
                  moe_route_source="prev_token")
    cand = {"id": "cdb3_moe", "family": "custom", "config": cfg, "extensions": {"engram_storage": "sd"},
            "weight_formats": {"resident": "INT4", "streamed": "INT4", "experts": "INT4", "lookup": "INT4"}}
    with pytest.raises(ValueError, match="multi-group MoE"):
        evaluate_candidate(cand, calibration, stream_fit, sim_version="v2.3")
    cand["extensions"]["sim_gap_ok_multi_group_moe"] = True
    row = evaluate_candidate(cand, calibration, stream_fit, sim_version="v2.3")
    assert "multi-group MoE" in row["sim_gap"]
    assert row["memory"]["sc64_payload_components"]["expert_pool"] == 5 * 2 * 10 * 522_240


def test_engram_calibration_versioned():
    import pytest
    from codesign.tools.capacity_candidates_v1 import ENGRAM_CALIBRATIONS
    calibration = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/calibration.json").read_text())
    stream_fit = json.loads((ROOT / "codesign/results/e2e-stage-primitives-sol5-v1/stream-fit.json").read_text())
    cand = _candidate(generate_candidates(), "A_engram_sd_6x")
    frozen = evaluate_candidate(cand, calibration, stream_fit, sim_version="v2.3")
    assert frozen == evaluate_candidate(cand, calibration, stream_fit, sim_version="v2.3", engram_calibration="v3-frozen")
    sol11 = evaluate_candidate(cand, calibration, stream_fit, sim_version="v2.3", engram_calibration="sol11")
    assert frozen["engram_calibration"] == {"version": "v3-frozen", "ms": 8.070}
    assert sol11["engram_calibration"] == {"version": "sol11", "ms": 6.68} == {"version": "sol11", "ms": ENGRAM_CALIBRATIONS["sol11"]}
    assert sol11["compute"]["stage_ms_per_token"]["engram"]["ms"] == pytest.approx(6.68)
    assert "SOL11" in sol11["compute"]["stage_ms_per_token"]["engram"]["evidence_label"]
    assert sol11["compute"]["ms_per_token"] < frozen["compute"]["ms_per_token"]
