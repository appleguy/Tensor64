"""Opt-in Pebble-25M Tick model contract; no emulator or console runs."""
from __future__ import annotations

import pytest

from . import pebble_25m_tick as p


def test_matrix_table_round_trips_the_pack_manifest():
    assert sum(m[1] * m[2] for m in p.MATRICES) == 24_428_224
    assert sum(p.code_bytes(m) for m in p.MATRICES) == 17_570_320
    assert sum(p.scale_bytes(m) for m in p.MATRICES) == 791_400
    assert p.POLICY_TILES_B == 18_374_720
    assert abs(p.gemv_cycles_v2() - 8_095_872) < 1.0
    assert abs(p.gemv_cycles_v2(bits=6) - 7_963_312.5) < 0.1


def test_w6_stream_is_the_measured_code_plus_scale_plus_500():
    assert p.W6_READ_B == 19_785_000
    assert p.W6_EXTRA_B == 500
    assert p.W6_READ_B + p.W6_EXTRA_B == p.W6_STREAM_B


def test_current_build_reproduces_pw6_and_ledger_error():
    current = p.price(p.plans()["current_pw6"])
    assert current["s_per_token"] == pytest.approx(8.725549, abs=1e-6)
    assert current["components_ms"]["pi_stream"] == pytest.approx(1_150.883, abs=1e-6)
    assert current["components_ms"]["gemv"] > 6_900
    assert current["critical_path"] == "CPU matvec"
    ledger = p.ledger_check()
    assert ledger["ratio"] == pytest.approx(8.9961, abs=1e-3)
    assert ledger["delta_pct"] == pytest.approx(799.6, abs=0.1)


def test_build_order_is_monotone_and_c_lands_on_cpsat_b():
    plans = p.plans()
    a = p.price(plans["a_rsp_only"])["s_per_token"]
    b = p.price(plans["b_pins_strict"])["s_per_token"]
    c = p.price(plans["c_pins_pipe"])["s_per_token"]
    assert a > b > c
    assert a == pytest.approx(1.9063, abs=1e-3)
    assert b == pytest.approx(1.5976, abs=1e-3)
    assert c == pytest.approx(0.8444, abs=5e-4)
    assert p.price(plans["c_pins_pipe"])["critical_path"].startswith("PI stream")


def test_c_steady_state_excludes_the_one_token_fill_tail():
    c = p.price(p.plans()["c_pins_pipe"])
    assert c["first_token_ms"] > c["wall_ms"]
    assert c["first_token_ms"] - c["wall_ms"] == pytest.approx(13.5, abs=0.5)


def test_strict_budget_and_ledger_pin_set():
    plans = p.plans()
    b_ram = p.ram(plans["b_pins_strict"])
    c_ram = p.ram(plans["c_pins_pipe"])
    assert b_ram["strict_status"] == "FITS"
    assert c_ram["total_B"] == 7_597_208
    assert c_ram["strict_slack_B"] == 272
    ledger = p.ram(p.PebblePlan(
        name="ledger", pack="policy5", gemv="rsp_v2", pins=p.LEDGER_PIN,
        pi_Bps=p.PI_IDLE_Bps, stage_B=p.STAGE_256K))
    assert ledger["strict_status"] == "OVER"
    assert ledger["strict_slack_B"] == -151_984
    assert p.plans()["b_pins_strict"].pinned_B() == 1_936_000


def test_plan_validation_rejects_unknown_values():
    with pytest.raises(ValueError):
        p.PebblePlan(name="x", pack="w9").validate()
    with pytest.raises(ValueError):
        p.PebblePlan(name="x", gemv="dsp").validate()
    with pytest.raises(ValueError):
        p.PebblePlan(name="x", gemv="rsp_v2", pins=("no.such.weight",)).validate()
    with pytest.raises(ValueError):
        p.PebblePlan(name="x", pi_Bps=0.0).validate()
    with pytest.raises(ValueError):
        p.PebblePlan(name="x", gemv="cpu", pins=p.B_PINS).validate()


def test_every_scenario_keeps_its_evidence_labels():
    summary = p.summary()
    assert summary["model"] == "inkling"
    for priced in summary["scenarios"].values():
        assert priced["evidence"] == "SIM-TICK"
        assert priced["component_evidence"]["gemv"]
        assert priced["component_evidence"]["whole_token"].startswith("SIM-TICK")
    assert "v2 RSP GEMV cycles" in " ".join(summary["unvalidated"])
    assert summary["cpsat"]["evidence"] == "SIM-CPSAT"


def test_cpu_resolution_brackets_emu_against_cpsat():
    r = p.cpu_non_gemv_resolution()
    assert r["emu_non_gemv_non_pi_ms"] == pytest.approx(798.1, abs=0.1)
    assert r["pw6_residual_ms"] == pytest.approx(613.4, abs=0.1)
    assert r["bracket_ms"] == (476.0, 909.0)
    assert r["believed_central_ms"] == pytest.approx(613.4, abs=0.1)


def test_pi_rate_and_cpu_sensitivity_do_not_hide_the_bottleneck():
    s = p.sensitivity()
    assert s["pi_rate"]["idle"]["s_per_token"] == pytest.approx(0.8444, abs=5e-4)
    assert s["pi_rate"]["recorded_pw6_demo_17.19"]["s_per_token"] == pytest.approx(0.9562, abs=1e-3)
    assert s["cpu_chain"]["pw6_residual"]["s_per_token"] == pytest.approx(0.8444, abs=5e-4)
    assert s["cpu_chain"]["cpsat_high"]["s_per_token"] > 0.91


def test_model_is_pure_and_default_off():
    a = p.price(p.plans()["c_pins_pipe"])
    b = p.price(p.plans()["c_pins_pipe"])
    assert a["wall_ms"] == b["wall_ms"]
    assert set(p.plans()) == {"current_pw6", "a_rsp_only", "b_pins_strict", "c_pins_pipe"}
