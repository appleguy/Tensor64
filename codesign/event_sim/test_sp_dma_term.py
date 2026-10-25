"""SP-DMA term gate: no leakage of held-out arms into the fit, labels and extrapolation flags, default Tick unchanged.

The regression-locked held-out errors are measurements of the model, not claims that it is accurate:
`all` misses by +6.65% because the additivity assumption fails there (PHYS interaction -11.1 clk).
"""
import ast
import copy
import hashlib
from pathlib import Path

import pytest

from . import sp_dma_term as t
from . import sp_dma_heldout_v1 as h
from .calibration import calibrate
from .freeze_shape import BROOT, BSESSIONS

TABLE = t.load_table()


def test_table_reproduces_note_values():
    arms = t.rom_arms(TABLE)
    # 2026-10-24_rsp_dma_hide_arms_physical_v1.md, mean of two sessions (rounded to 0.1)
    for arm, note in (("all", 164.1), ("prod", 118.1), ("pfout", 106.8), ("pfhide", 106.6)):
        assert arms[arm]["mean"] == pytest.approx(note, abs=0.06)
    p = t.fit(TABLE)
    assert (p.issue128, p.act_blocking, p.out_per8, p.xfer1k) == pytest.approx((46.0, 68.5, 9.2, 16.3), abs=0.06)


def test_fit_never_reads_held_out_arms():
    stripped = copy.deepcopy(TABLE)
    for session in stripped["roms"][t.CAL_ROM]["sessions"].values():
        for arm in t.HELD_OUT_ARMS + ("nodma",):
            session["arm_minus_nodma"].pop(arm, None)
        for cause in list(session["cause_deltas"]):
            if cause not in t._CAUSE_KEY.values():
                session["cause_deltas"].pop(cause)
    assert t.fit(stripped) == t.fit(TABLE)


def test_fit_arms_reproduced_exactly():
    p = t.fit(TABLE)
    arms = t.rom_arms(TABLE)
    for arm in t.FIT_ARMS:
        pred = t.price(t.ARM_CONFIG[arm], p, table=TABLE, prefer_measured=False)
        assert pred.clk_per_tile == pytest.approx(arms[arm]["mean"], abs=1e-9)


def test_held_out_errors_are_the_recorded_ones():
    rows = {r["arm"]: r for r in h.evaluate(TABLE)["held_out_arms"]}
    assert set(rows) == set(t.HELD_OUT_ARMS)
    assert rows["pfout"]["error_pct"] == pytest.approx(-0.19, abs=0.02)
    assert rows["prod"]["error_pct"] == pytest.approx(-1.96, abs=0.02)
    assert rows["all"]["error_pct"] == pytest.approx(+6.65, abs=0.02)
    assert all(r["status"] == "COMPOSED" for r in rows.values())


def test_label_source_and_extrapolation_status():
    ok = t.price(t.ARM_CONFIG["pfact"], table=TABLE)
    assert ok.label == t.LABEL == "SIM-TICK-PHYS-CALIBRATED"
    assert "pf8/pf/pfact/pfhide/pfout8" in ok.calibration_source and "c842454fb368" in ok.calibration_source
    assert ok.status == "MEASURED" and ok.phys_arm == "pfact" and ok.phys_arm_role == "fit"
    held = t.price(t.ARM_CONFIG["all"], table=TABLE)
    assert held.status == "MEASURED" and held.phys_arm_role == "held-out"
    # activation DMA without a weight prefetch in the tile: queue context never measured
    no_pf = t.price(t.DmaConfig("none", "blocking128", "none"), table=TABLE)
    assert no_pf.status == "EXTRAPOLATED" and no_pf.extrapolation_notes
    # different tile body length: wait/exposure terms were measured at one body length
    longer = t.price(t.ARM_CONFIG["pf"], table=TABLE, body_clk=1200.0)
    assert longer.status == "EXTRAPOLATED" and "body" in longer.extrapolation_notes[0]
    near = t.price(t.ARM_CONFIG["pf"], table=TABLE, body_clk=870.0)
    assert near.status == "MEASURED"
    composed = t.price(t.DmaConfig("1KiB", "blocking128", "per8_128"), table=TABLE)
    assert composed.status == "COMPOSED" and composed.clk_per_tile == pytest.approx(138.28, abs=0.05)


def test_unsupported_values_are_unpriced():
    for kwargs in ({"weight": "4KiB"}, {"activation": "async256"}, {"output": "per16_128"}):
        with pytest.raises(ValueError, match="UNPRICED"):
            t.DmaConfig(**kwargs)


def test_ticks_conversion_and_control():
    nodma = t.price(t.ARM_CONFIG["nodma"], table=TABLE)
    assert nodma.clk_per_tile == 0 and nodma.status == "MEASURED"
    pf = t.price(t.ARM_CONFIG["pf"], table=TABLE)
    assert pf.ticks_per_tile == pytest.approx(pf.clk_per_tile * 0.75)
    # analysis.json: 33.1982 ticks = 44.264 clk
    assert 33.1982 / 44.264 == pytest.approx(t.TICKS_PER_CLK, rel=1e-4)


def test_default_calibration_unchanged_and_transform_is_targeted():
    cal = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    before = dict(cal.rsp_ticks)
    ident = max(cal.rsp_ticks)
    same = t.dma_whatif_transform({ident: 100}, t.ARM_CONFIG["pfact"], t.ARM_CONFIG["pfact"])(cal)
    assert same.rsp_ticks == before                                  # identity when base == new
    lever = t.dma_whatif_transform({ident: 100}, t.ARM_CONFIG["pfact"], t.ARM_CONFIG["pfhide"])
    out = lever(cal)
    assert cal.rsp_ticks == before                                   # input calibration not mutated
    changed = [k for k in before if out.rsp_ticks[k] != before[k]]
    assert changed == [ident]
    # pfact -> pfhide is the measured 22.5 clk saving per tile (both MEASURED arms): about -16.9 ticks x 100 tiles
    arms = t.rom_arms(TABLE)
    expected = (arms["pfhide"]["mean"] - arms["pfact"]["mean"]) * t.TICKS_PER_CLK * 100
    assert expected == pytest.approx(-1688.9, abs=1.0)
    assert out.rsp_ticks[ident] - before[ident] == round(before[ident] + expected) - before[ident]
    assert out.program == cal.program and out.pi_ticks == cal.pi_ticks


def test_transform_refuses_extrapolated_and_unknown_ids():
    with pytest.raises(ValueError, match="EXTRAPOLATED"):
        t.dma_whatif_transform({1: 1}, t.ARM_CONFIG["pf"], t.DmaConfig("none", "blocking128", "none"))
    t.dma_whatif_transform({1: 1}, t.ARM_CONFIG["pf"], t.DmaConfig("none", "blocking128", "none"), allow_extrapolated=True)
    cal = calibrate("p5_sd8_hold_steady", capture_root=BROOT, sessions=BSESSIONS)
    with pytest.raises(ValueError, match="not in calibration"):
        t.dma_whatif_transform({10**9: 1}, t.ARM_CONFIG["pf"], t.ARM_CONFIG["pfact"])(cal)


def test_committed_data_matches_private_captures_when_present():
    if not all((s["dir"] / r / "capture.analysis.json").exists() for s in h.SOURCES.values() for r in s["runs"]):
        pytest.skip("Tensor64-Private captures not mounted")
    for key, src in h.SOURCES.items():
        for run, sess in TABLE["roms"][key]["sessions"].items():
            raw = (src["dir"] / run / "capture.analysis.json").read_bytes()
            assert hashlib.sha256(raw).hexdigest() == sess["analysis_sha256"]


def test_term_module_imports_only_stdlib():
    """The term cannot reach the frozen Sum code or any Tick path except through the opt-in transform."""
    tree = ast.parse(Path(t.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module in {"__future__", "dataclasses", "pathlib", "typing"}, node.module
        elif isinstance(node, ast.Import):
            assert {a.name for a in node.names} <= {"json", "math"}
