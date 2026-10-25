"""Freeze checks for the v1 architecture family cards (ANALYTIC only: no model, simulator or hardware).

Source: ChatGPT thread 20261025-025227-e797 turn 1, harvested by t64-codesign 2026-10-25. The delivered JSON is frozen
byte for byte; these tests re-derive its numbers independently of the delivered script and pin the freeze contract.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE.parent
REPO = CARDS.parents[1]
FROZEN = CARDS / "2026-10-25_architecture_family_cards_frozen_v1.json"
SIDECAR = CARDS / "2026-10-25_architecture_family_cards_frozen_v1.sha256"
FREEZE_SHA = "09bf7ac4d2447df005114a8659f64d86aed61cc4104339892921b6e600fba2dd"

sys.path.insert(0, str(REPO / "experiments" / "geometry_compute_bound_v1"))
import geometry_matched_compute as gm  # noqa: E402

FAST_PI = 19_466_000
LOADED_PI = 18_545_000
GEMV_PHYS = 120_662_000
GEMV_APPROX = 130_000_000


def cards():
    data = json.loads(FROZEN.read_text())
    return {c["id"]: c for c in data["cards"]}


def test_freeze_hash_and_sidecar():
    digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    assert digest == FREEZE_SHA
    assert SIDECAR.read_text().split()[0] == FREEZE_SHA


def test_script_rebuilds_frozen_bytes(tmp_path):
    env = dict(os.environ, T64_CARDS_OUT=str(tmp_path))
    out = subprocess.run([sys.executable, "-I", str(CARDS / "build_family_cards.py")], env=env,
                         capture_output=True, text=True, check=True).stdout
    assert FREEZE_SHA in out
    assert (tmp_path / FROZEN.name).read_bytes() == FROZEN.read_bytes()


def test_dense_components_and_pi_bytes_independent():
    c = cards()["dense_sd_engram"]
    d, v, hk, hd, ffn = 512, 8192, 2, 64, 1344
    qo, kv, f = 2 * d * d, 2 * d * hk * hd, 3 * d * ffn
    assert (qo, kv, f) == (524_288, 131_072, 2_064_384)
    assert c["parameters_total"]["value"] == 10 * (qo + kv + f) + 2 * v * d == 35_586_048
    # one pack per physical block, INT4 codes only; embedding and head are resident
    assert c["per_token_pi"]["streamed_weight_code_bytes"]["value"] == 10 * (qo + kv + f) // 2 == 13_598_720
    # 2 loops over every block, K/V projected in the first loop only (production semantics)
    assert c["rsp"]["gemv_macs"]["value"] == 20 * (qo + f) + 10 * kv + v * d == 57_278_464
    assert (20 * (qo + f) + 10 * kv) // 2048 == 25_920


def test_dense_macs_match_geometry_module():
    c = cards()["dense_sd_engram"]
    attn = c["rsp"]["extra_attention_scan_router_mac_equivalents"]["attention_qk_av"]["value"]
    assert c["rsp"]["gemv_macs"]["value"] + attn == gm.active_macs(gm.GEOMETRIES["D"], True)


def test_moe_is_dense_active_path_and_a2_geometry():
    m = cards()["lookahead_moe_sd_engram"]
    d = cards()["dense_sd_engram"]
    g = m["geometry"]
    assert g["shared_ffn_hidden"] + g["expert_ffn_hidden"] == d["geometry"]["ffn_hidden"] == 1344
    assert g["experts_per_block"] == 10 and g["top_k"] == 1
    assert m["per_token_pi"]["streamed_weight_code_bytes"]["value"] == d["per_token_pi"]["streamed_weight_code_bytes"]["value"]
    assert m["rsp"]["gemv_macs"]["value"] == d["rsp"]["gemv_macs"]["value"]
    dm, ff_s, ff_e, v = 512, 3 * 512 * 704, 3 * 512 * 640, 8192
    total = 10 * (2 * dm * dm + 2 * dm * 2 * 64 + ff_s + 10 * ff_e) + 10 * dm * 10 + 2 * v * dm
    assert m["parameters_total"]["value"] == total == 124_110_848
    raw = (total - 10 * dm * 10) // 2
    assert m["cartridge_layout"]["raw_codes_excluding_router_B"]["value"] == raw == 62_029_824
    assert raw < 64 * 1024 * 1024
    assert 8_388_608 - 8_152_736 == 235_872  # RDRAM headroom quoted from the A2 physical note
    a2 = (REPO / "docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md").read_text()
    assert "shared FFN 704 + 1 of 10 experts F640, top-1" in a2 and "8,152,736" in a2


def test_hybrid_components_state_and_pi():
    h = cards()["ssm_attention_engram"]
    d, v = 512, 8192
    mamba, attn = 859_800, 2 * d * d + 2 * d * 2 * 64
    assert attn == 655_360
    nonembed = 3 * mamba + 2 * attn + 5 * 3 * d * 1536
    assert nonembed == 15_686_600
    assert h["parameters_total"]["value"] == nonembed + 2 * v * d == 24_075_208
    assert h["per_token_pi"]["streamed_weight_code_bytes"]["value"] == nonembed // 2 == 7_843_300
    state = 8 * 64 * 64
    assert state == 32_768
    assert h["state"]["int16_scan_state_bytes"]["value"] == 3 * state * 2 == 196_608
    assert h["state"]["int32_scan_state_bytes"]["value"] == 3 * state * 4 == 393_216
    assert h["state"]["int16_read_plus_write_bytes_per_token"]["value"] == 393_216
    assert h["rsp"]["gemv_macs"]["value"] == 3 * (856_064 + 3 * d * 1536) + 2 * (attn + 3 * d * 1536) + v * d == 19_869_696
    # known size gap against a 5-attention-layer control (arm draft allows +-3%): recorded, not hidden
    control = 5 * (attn + 3 * d * 1536)
    assert abs(nonembed / control - 1) > 0.03


def test_occupancy_bands_use_documented_rates():
    for c in cards().values():
        pi = c["per_token_pi"]["streamed_weight_code_bytes"]["value"]
        band = c["per_token_pi"]["calculated_weight_bus_occupancy_ms_band"]["value"]
        assert band == [round(1000 * pi / FAST_PI, 3), round(1000 * pi / LOADED_PI, 3)]
        mac = c["rsp"]["gemv_macs"]["value"]
        rband = c["rsp"]["optimistic_to_measured_stage_occupancy_ms_band"]["value"]
        assert rband == [round(1000 * mac / GEMV_APPROX, 3), round(1000 * mac / GEMV_PHYS, 3)]
        low = c["analytic_ms_per_token"]["lower_bound_ms"]["value"]
        assert low == max(band[0], rband[0])


def test_freeze_contract_no_end_to_end_number_and_empty_sim_tick():
    data = json.loads(FROZEN.read_text())
    assert data["measured_constants"]["mamba_scan_phys_ms"] is None
    for c in data["cards"]:
        assert c["sim_tick"] == ""
        assert c["checkpoint"] is None
        a = c["analytic_ms_per_token"]
        assert a["upper_bound_ms"] is None and a["end_to_end_prediction_ms"] is None
    assert [c["id"] for c in data["cards"]] == ["dense_sd_engram", "lookahead_moe_sd_engram", "ssm_attention_engram"]
    assert data["decision"]["new_probe_rom_and_sim_priority"] == ["lookahead_moe_sd_engram", "ssm_attention_engram"]
