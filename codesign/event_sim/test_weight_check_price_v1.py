import re

from . import weight_check_price_v1 as W


def test_geometry_matches_readme_and_tiles():
    g = W.geometry()
    assert g["record_bytes"] == g["readme_record_bytes"] == 1_378_688
    assert g["tiles"] == 1328 and g["codes_bytes"] == 1328 * 1024
    assert g["non_code_bytes"] == 18_816 == g["scales_bytes"] + g["tail_bytes"]
    assert g["words"] * 4 == g["record_bytes"] and g["lines"] * 16 == g["record_bytes"]


def test_rsp_signature_cost_is_64_clk_per_tile_and_constant_merge_is_free():
    s = W.rsp_signature()
    assert s["base_clk_per_tile"] == 827 and s["merged_constants_clk"] == 827
    assert s["best"] in ("P2_one_per_quad", "P3_one_per_quad_late") and s["delta_clk_per_tile"] == 64
    assert s["placements"]["P1_after_first_quad"]["delta"] == 96 and s["placements"]["P4_spread"]["delta"] == 112


def test_signature_registers_are_free_after_merge_and_macro_never_reads_vco():
    text = W.KERNEL.read_text()
    mac = W._macro(text)
    merged = W.merged_constants(mac)
    assert not re.search(r"\$v2[567]\b", merged)
    # v25-v27 appear in the kernel only in the two unpack macros and the two constant-load blocks (lqv $v24..$v27)
    outside = text.replace(mac, "")
    outside = re.sub(r"\.macro unpack_4words.*?\.endm", "", outside, flags=re.S)
    uses = [l.strip() for l in outside.splitlines() if re.search(r"\$v2[567]\b", l)]
    assert sorted(uses) == sorted(["lqv $v25,0,0x10,t0", "lqv $v26,0,0x20,t0", "lqv $v27,0,0x30,t0",
                                   "lqv $v25, 0, 0x10, t0", "lqv $v26, 0, 0x20, t0", "lqv $v27, 0, 0x30, t0"])
    # vaddc in the signature only sets VCO; no VCO reader (vadd/vsub without c) inside the macro
    assert not re.search(r"\bvadd\s|\bvsub\s", mac)


def test_cpu_option_ordering_and_read_floor():
    geo = W.geometry()
    cfg = W.CONFIGS["G5L2"]
    ms = {o["key"]: W.price_cpu(geo, cfg, o, W.V["line_fill_ns_seq"])["ms_per_token"] for o in W.CPU_OPTIONS}
    assert ms["E_fletcher64"] < ms["D_fletcher32"] < ms["C_crc32_slice4"] < ms["B_crc32_table256"] < ms["A_crc32_bitwise"]
    floor = W.read_floor_ms(geo, cfg, W.V["line_fill_ns_seq"])
    assert abs(floor - 367.9) < 0.1 and ms["E_fletcher64"] > floor
    assert ms["C_crc32_slice4"] > 1000.0  # no CPU CRC32 fits any token budget


def test_error_model_rule_of_three_and_reread_bounds():
    geo = W.geometry()
    e = W.error_model(geo, W.CONFIGS["G5L2"])
    assert abs(e["lambda95_per_word"] - 3.0 / (2816 * 2**20 / 4)) < 1e-18
    assert abs(e["errors_per_token_95"] - 0.01401) < 1e-4
    assert abs(e["reread_record_ms_worst"] - (1_378_688 / 19.46e6 + 1_378_688 / 14.815e6) * 1e3 - 0.1) < 1e-6
    assert e["reread_matrix_ms_worst"] < e["reread_record_ms_worst"]


def test_rsp_route_total_is_small_and_reported_per_config():
    r = W.build()
    g5 = r["options"]["G5L2"]["RSP_signature_plus_cpu_companion"]
    assert 30.0 < g5["ms_per_token"] < 40.0 and g5["pct_of_wall_g5l2"] < 5.0
    assert r["options"]["G3R2"]["RSP_signature_plus_cpu_companion"]["ms_per_token"] < g5["ms_per_token"]
