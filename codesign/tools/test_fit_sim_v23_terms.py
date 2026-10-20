from codesign.tools.fit_sim_v23_terms import TPS, _d32, x5_from_cases


def _ticks(ms):
    return int(ms * TPS / 1000.0)


def test_d32_handles_32_bit_wrap():
    assert _d32(0xFFFFFFF0, 0x10) == 0x20


def test_x5_decomposition_other_ms_and_per_byte_coefficients():
    ctrl = {"ms_per_decoded_token": 440.0, "stage_sum_ticks": _ticks(438.0), "unattributed_ticks": _ticks(1.0)}
    x5 = {"ms_per_decoded_token": 840.0, "stage_sum_ticks": _ticks(444.0), "unattributed_ticks": _ticks(395.0),
          "pi_bytes_per_token": 6_000_000,
          "decode_layer_boundaries": [{"group": "0", "pass": "0", "layer": "0", "wait_ticks": str(_ticks(100.0)),
                                       "pi_transfer_ticks": str(_ticks(100.0))},
                                      {"group": "0", "pass": "1", "layer": "0", "wait_ticks": "0", "pi_transfer_ticks": "0"}]}
    from pathlib import Path
    out = x5_from_cases(x5, ctrl, Path("strict.json"))
    assert abs(out["decoded_token_wait_ms"] - 100.0) < 1e-3
    assert abs(out["other_ms"] - (840.0 - 444.0 - 100.0 - 1.0)) < 1e-3
    assert abs(out["maint_ms_per_byte_x5_hitops"] - out["other_ms"] / 6_000_000) < 1e-12
    assert abs(out["stream_stage_slowdown_ms_per_byte"] - 6.0 / 6_000_000) < 1e-9
    assert out["label"].startswith("SIM-FIT from MEASURED-PHYS")
