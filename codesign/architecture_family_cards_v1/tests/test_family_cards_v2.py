"""Freeze and arithmetic checks for the v2 architecture family cards (ANALYTIC only: no model, simulator or hardware).

Source: ChatGPT thread 20261025-025227-e797 turn 2, harvested by t64-codesign 2026-10-25. The delivered JSON is frozen
byte for byte; these tests re-derive its numbers without importing the delivered script, re-read the cited repo
evidence, and pin one known erratum (all-expert signature bank) so a later v3 has to change it on purpose.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE.parent
REPO = CARDS.parents[1]
V1 = CARDS / "2026-10-25_architecture_family_cards_frozen_v1.json"
V2 = CARDS / "2026-10-25_architecture_family_cards_frozen_v2.json"
SIDE2 = CARDS / "2026-10-25_architecture_family_cards_frozen_v2.sha256"
V1_SHA = "09bf7ac4d2447df005114a8659f64d86aed61cc4104339892921b6e600fba2dd"
V2_SHA = "ce7340705a0b1a864755b701e8ddbea4c3296f85f77cfb51557fb937e9739961"
NOTES = REPO / "docs" / "research_notes"
FAST_PI, LOADED_PI = 19_466_000, 18_545_000
GEMV_PHYS, GEMV_APPROX = 120_662_000, 130_000_000
RDRAM, STRETCH, A2_HIGHWATER = 8_388_608, 8_357_228, 8_152_736


def cards():
    return {c["id"]: c for c in json.loads(V2.read_text())["cards"]}


def test_v2_freeze_hash_sidecar_and_v1_untouched():
    assert hashlib.sha256(V2.read_bytes()).hexdigest() == V2_SHA
    assert SIDE2.read_text().split()[0] == V2_SHA
    assert hashlib.sha256(V1.read_bytes()).hexdigest() == V1_SHA
    assert json.loads(V2.read_text())["supersedes_sha256"] == V1_SHA


def test_v2_script_rebuilds_frozen_bytes(tmp_path):
    shutil.copy(V1, tmp_path / V1.name)
    shutil.copy(CARDS / "build_family_cards_v2.py", tmp_path / "build_family_cards_v2.py")
    out = subprocess.run([sys.executable, "-I", str(tmp_path / "build_family_cards_v2.py")],
                         capture_output=True, text=True, check=True).stdout
    assert V2_SHA in out
    assert (tmp_path / V2.name).read_bytes() == V2.read_bytes()
    assert (tmp_path / SIDE2.name).read_bytes() == SIDE2.read_bytes()


def test_hybrid_v2_size_match_and_costs_independent():
    h = cards()["ssm_attention_engram"]
    d, v, ffn_old, ffn_new = 512, 8192, 1536, 1472
    mamba, attn = 859_800, 2 * d * d + 2 * d * 2 * 64
    control = 5 * (attn + 3 * d * ffn_old)
    assert control == 15_073_280
    nonembed = 3 * mamba + 2 * attn + 5 * 3 * d * ffn_new
    assert nonembed == 15_195_080
    assert round(100 * (nonembed - control) / control, 6) == 0.808052 and abs(nonembed / control - 1) < 0.03
    assert h["parameters_total"]["value"] == nonembed + 2 * v * d == 23_583_688
    assert h["parameter_matching"]["hybrid_non_embedding"]["value"] == nonembed
    assert h["parameter_matching"]["control_non_embedding"]["value"] == control
    assert h["per_token_pi"]["streamed_weight_code_bytes"]["value"] == nonembed // 2 == 7_597_540
    macs = 3 * (856_064 + 3 * d * ffn_new) + 2 * (attn + 3 * d * ffn_new) + v * d
    assert macs == h["rsp"]["gemv_macs"]["value"] == 19_378_176
    pi = 7_597_540
    assert h["per_token_pi"]["calculated_weight_bus_occupancy_ms_band"]["value"] == [
        round(1000 * pi / FAST_PI, 3), round(1000 * pi / LOADED_PI, 3)] == [390.298, 409.681]
    assert h["rsp"]["optimistic_to_measured_stage_occupancy_ms_band"]["value"] == [
        round(1000 * macs / GEMV_APPROX, 3), round(1000 * macs / GEMV_PHYS, 3)] == [149.063, 160.599]


def test_a2_rdram_budget_sums_and_remaining():
    b = cards()["lookahead_moe_sd_engram"]["state"]["rdram_budget_v2"]
    items = {i["name"]: i["bytes"]["value"] for i in b["incremental_items"] if i["bytes"] is not None}
    unquantified = [i for i in b["incremental_items"] if i["bytes"] is None]
    assert len(unquantified) == 1 and unquantified[0]["evidence"].startswith("UNVERIFIED")  # explicit unknown, not zero
    real_engram = 132_096 + 8_192 + 40_256
    check_dense = 3_520 + 64 + 527
    assert sum(items.values()) - items["per-expert signature directory expansion beyond dense directory"] == real_engram + check_dense == 184_655
    assert RDRAM - A2_HIGHWATER - 184_655 == 51_217 and STRETCH - A2_HIGHWATER - 184_655 == 19_837
    assert RDRAM - A2_HIGHWATER == 235_872 and STRETCH - A2_HIGHWATER == 204_492
    note = (NOTES / "2026-10-22_a2_cdb3moe_physical_results_v1.md").read_text()
    assert "8,152,736" in note and "64DD mode: Disabled" in note and "0x3800000" in note


def test_all_expert_signature_bank_erratum_is_pinned():
    # delivered figure: 8 B Fletcher per layer; source layout: Fletcher-64 = s1 + s2 = 16 B per layer, 352 = 7*48 + 16
    directory = (REPO / "benchmarks/n64/wcheck_v1/wcheck_directory.py").read_text()
    assert "ENTRY_BYTES = 352" in directory and "SIG_BYTES = 48" in directory and "NMAT = 7" in directory
    assert 7 * 48 + 16 == 352
    delivered = 10 * (37 * 48 + 8) - 10 * 352
    corrected = 10 * (37 * 48 + 16) - 10 * 352
    assert delivered == 14_320 and corrected == 14_400
    b = cards()["lookahead_moe_sd_engram"]["state"]["rdram_budget_v2"]
    assert {i["name"]: i["bytes"]["value"] for i in b["incremental_items"] if i["bytes"] is not None}[
        "per-expert signature directory expansion beyond dense directory"] == delivered
    assert 184_655 + corrected == 199_055
    assert RDRAM - A2_HIGHWATER - 199_055 == 36_817 and STRETCH - A2_HIGHWATER - 199_055 == 5_437


def test_scan_issue_accounts_match_row_loop_and_pipe_registration():
    mac = cards()["ssm_attention_engram"]["rsp"]["extra_attention_scan_router_mac_equivalents"]
    assert mac["mamba_scan_row_no_pair_account_three_layers"]["value"] == 3 * 512 * 102 == 156_672
    assert 3 * 512 * 76 == 116_736
    pipe = json.loads((REPO / "benchmarks/n64/rsp/predictions_pipe_mamba_scan_row.json").read_text())
    assert pipe["row_loop"] == {"instructions": 102, "vector_unit": 26, "scalar_unit": 76}


def test_cited_physical_anchors_exist_in_repo_notes():
    a2 = (NOTES / "2026-10-24_a2_fastpi_heldout_n3_result_v1.md").read_text()
    assert "885.294" in a2 and "913.856" in a2 and round(913.856 - 885.294, 3) == 28.562
    chk = (NOTES / "2026-10-24_fast_pi_per_pack_check_integration_console_v1.md").read_text()
    assert all(x in chk for x in ("839.298", "839.319", "875.922", "876.073", "+36.689"))
    soak = (NOTES / "2026-10-24_fast_pi_soak_v1.md").read_text()
    assert all(x in soak for x in ("18.587", "18.596", "18.589", "18.545")) and "## Part 5" not in soak
    arm = (NOTES / "2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md").read_text()
    assert "attention at layers 2 and 4, 1-indexed" in arm


def test_v2_contract_no_end_to_end_number_and_empty_sim_tick():
    data = json.loads(V2.read_text())
    for c in data["cards"]:
        assert c["sim_tick"] == "" and c["checkpoint"] is None
        a = c["analytic_ms_per_token"]
        assert a.get("upper_bound_ms") in (None, "") or a["upper_bound_ms"] is None
        assert a.get("end_to_end_prediction_ms") is None
    assert data["measured_constants"]["a2_no_sd_fast_ms"]["value"] == 885.294
    assert data["measured_constants"]["a2_sd8_standin_hold_fast_ms"]["value"] == 913.856
