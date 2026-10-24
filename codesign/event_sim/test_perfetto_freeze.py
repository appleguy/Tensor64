"""Freeze Perfetto exporter: pure Hermetic shape/provenance tests plus optional A2 test."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import perfetto_freeze as pf
from .perfetto_sim_vs_phys import LANES, MEAS_PID, SIM_PID
from .resim import Prediction
from .trace import TICKS_HZ

MS = TICKS_HZ // 1000


def _pred(case="p5_steady"):
    return Prediction(
        case, "none", [0, 10 * MS, 20 * MS, 30 * MS],
        [8 * MS, 18 * MS, 28 * MS, 37 * MS],
        10 * MS,
        [("pi", 8 * MS, 14 * MS, "load1"),
         ("isr", 11 * MS, 12 * MS, "pi"),
         ("rsp", 20 * MS, 23 * MS, "gemv"),
         ("sd", 24 * MS, 25 * MS, "read"),
         ("cpu", 26 * MS, 28 * MS, "head"),
         ("pi_fence", 32 * MS, 35 * MS, "blocked")],
        {}, [], 0,
    )


def test_three_token_windows_and_lane_source_without_fabricating_token_four():
    doc = pf.prediction_trace(_pred(), freeze="example", case="p5_steady", pi="fast")
    windows = doc["metadata"]["token_windows"]
    assert [w["token"] for w in windows] == [1, 2, 3]
    assert [w["duration_us"] for w in windows] == pytest.approx([10000, 10000, 7000])
    assert [w["end_marker"] for w in windows] == ["next TOKEN_BEG", "next TOKEN_BEG", "TOKEN_END"]
    assert doc["metadata"]["source"] == "SIM-TICK"
    x = [e for e in doc["traceEvents"] if e["ph"] == "X"]
    assert {e["tid"] for e in x} == {
        LANES["PI"], LANES["ISR"], LANES["RSP"],
        LANES["SD"], LANES["CPU"], LANES["CPU wait"],
    }
    assert all(e["pid"] == SIM_PID and e["args"]["source"] == "SIM-TICK" for e in x)
    assert all(e["args"]["freeze"] == "example" for e in x)
    assert all(e["ts"] >= 0 and e["dur"] > 0 for e in x)
    pi = next(e for e in x if e["cat"] == "pi")
    assert pi["ts"] == 0 and pi["dur"] == pytest.approx(4000)
    assert pi["args"]["clipped"] is True
    final_wait = next(e for e in x if e["cat"] == "pi_fence")
    assert final_wait["args"]["token"] == 3
    assert final_wait["ts"] == pytest.approx(22000)


def test_unfinished_or_invalid_prediction_rejected():
    bad = _pred()
    bad.token_ends[3] = bad.token_starts[3]
    with pytest.raises(pf.FreezeTraceError, match="complete"):
        pf.prediction_trace(bad, freeze="x", case="x", pi="ctrl")
    bad = _pred()
    bad.token_starts[2] = bad.token_starts[1]
    with pytest.raises(pf.FreezeTraceError, match="increasing"):
        pf.prediction_trace(bad, freeze="x", case="x", pi="ctrl")


def test_forbid_frozen_and_canonical_destinations():
    for root in pf._FORBIDDEN:
        with pytest.raises(pf.FreezeTraceError, match="protected"):
            pf._safe_output(root / "new" / "sub")
    with pytest.raises(pf.FreezeTraceError, match="unsupported"):
        pf._freeze_inputs("../../run")


def test_export_only_writes_under_out_and_keeps_sources_separate(tmp_path, monkeypatch):
    import hashlib
    for session in ("s1", "s2"):
        (tmp_path / session).write_text("pinned-" + session)
    frozen_path = tmp_path / "freeze.json"
    cases = {"p5_steady": "none", "p5_sd8_hold_steady": "hold"}
    frozen_path.write_text(json.dumps({
        "input_sha256": {
            str(tmp_path / s): hashlib.sha256((tmp_path / s).read_bytes()).hexdigest()
            for s in ("s1", "s2")
        },
        "forecast": {c: {pi: {"wall_ms_per_token": 10.0} for pi in ("ctrl", "fast")}
                     for c in cases},
    }))
    fz = SimpleNamespace(CASES=cases, CROOT=tmp_path, P1=("s1",), P2=("s2",),
                         OUT=frozen_path)
    monkeypatch.setattr(pf, "_freeze_inputs", lambda name: (fz, 0.75, "sha"))
    def fake_cal(case, *, capture_root, sessions):
        return SimpleNamespace(case=case, input_paths=[tmp_path / sessions[0]])
    monkeypatch.setattr(pf, "calibrate", fake_cal)
    monkeypatch.setattr(pf, "router_calibration", lambda a, b: {})
    monkeypatch.setattr(pf, "RouterPlacement", lambda *a, **k: object())
    monkeypatch.setattr(pf, "scaled", lambda c, r: c)
    monkeypatch.setattr(pf, "sim_from_inputs",
                        lambda c, p, ext, *, freeze, pi, stage_check:
                            (pf.prediction_trace(_pred(c.case), freeze=freeze, case=c.case, pi=pi),
                             _pred(c.case)))
    capture = tmp_path / "cap"
    (capture / "trace").mkdir(parents=True)
    measured = {"traceEvents": [
        {"ph": "X", "cat": "token", "name": f"Token {t} Window",
         "pid": 1, "tid": 1, "ts": t * 10000.0, "dur": 9000.0}
        for t in range(4)
    ] + [{"ph": "X", "cat": "pi", "name": "DMA", "pid": 1,
           "tid": LANES["PI"], "ts": 11000.0, "dur": 100.0}]}
    for case in fz.CASES:
        (capture / "trace" / (case + ".json")).write_text(json.dumps(measured))
    out = tmp_path / "out"
    results = pf.export_freeze("a2_pifast_v2_passend", out, capture=capture)
    assert len(results) == 4
    traces = list(out.glob("*.json"))
    assert len(traces) == 8  # four 3-token SIM files, four 1-token SIM-vs-MEAS overlays
    assert all(p.parent == out and p.stat().st_size > 0 for p in traces)
    assert all(p.bytes > 0 for p in results)
    assert all(p.wall_ms_per_token == pytest.approx(10) for p in results)
    assert {p.name for p in tmp_path.glob("*.json")} == {"freeze.json"}
    sim = json.loads((out / "a2_pifast_v2_passend.p5_steady.fast.sim_tick.json").read_text())
    assert sim["metadata"]["tokens"] == [1, 2, 3]
    both = json.loads((out / "a2_pifast_v2_passend.p5_steady.fast.token1.sim_vs_meas.json").read_text())
    labels = {e["args"]["source"] for e in both["traceEvents"] if e.get("ph") == "X"}
    assert labels == {"SIM-TICK", "MEAS-PHYS"}
    assert not list(out.glob("*.ctrl.token*.sim_vs_meas.json"))
    freeze = json.loads(frozen_path.read_text())
    freeze["forecast"]["p5_steady"]["ctrl"]["wall_ms_per_token"] = 11.0
    frozen_path.write_text(json.dumps(freeze))
    with pytest.raises(pf.FreezeTraceError, match="frozen"):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "bad-forecast")
    assert not (tmp_path / "bad-forecast").exists()
    freeze["forecast"]["p5_steady"]["ctrl"]["wall_ms_per_token"] = 10.0
    frozen_path.write_text(json.dumps(freeze))
    (tmp_path / "s1").write_text("tampered")
    with pytest.raises(pf.FreezeTraceError, match="SHA"):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "bad-input")
    assert not (tmp_path / "bad-input").exists()


def test_bad_capture_fails_without_writing_output(tmp_path, monkeypatch):
    out_file = tmp_path / "freeze.json"
    out_file.write_text(json.dumps({"forecast": {}, "input_sha256": {}}))
    fz = SimpleNamespace(CASES={"p5_steady": "none"}, OUT=out_file)
    monkeypatch.setattr(pf, "_freeze_inputs", lambda name: (fz, 0.75, "sha"))
    with pytest.raises(FileNotFoundError):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "out",
                         capture=tmp_path / "missing")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(
    not pf.RATE_FILE.exists()
    or not Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/"
                "20261022T162608Z_P1gap_r1/trace/p5_steady.csv").exists(),
    reason="real A2 P1G/P2G calibration or frozen rate source not mounted",
)
def test_actual_a2_v2_freeze_inputs_produce_trace(tmp_path):
    results = pf.export_freeze("a2_pifast_v2_passend", tmp_path)
    assert len(results) == 4
    for entry in results:
        doc = json.loads(entry.path.read_text())
        assert doc["metadata"]["source"] == "SIM-TICK"
        assert doc["metadata"]["router_forced_at"] == "pass_end"
        assert [w["token"] for w in doc["metadata"]["token_windows"]] == [1, 2, 3]
        spans = [e for e in doc["traceEvents"] if e["ph"] == "X"]
        assert {e["args"]["source"] for e in spans} == {"SIM-TICK"}
        assert {LANES["CPU"], LANES["RSP"], LANES["PI"], LANES["CPU wait"]} <= {e["tid"] for e in spans}
