"""SIM-TICK beside MEAS-PHYS Perfetto trace: clipping, alignment, labels, error paths."""
from __future__ import annotations

import json

import pytest
from .calibration_inputs import calibration_available

from .calibration import CAP_ROOT
from .perfetto_sim_vs_phys import (LANES, MEAS_PID, SIM_PID, PerfettoError, combine, lanes_busy_ms, measured_events,
                                   sim_events, write)
from .resim import Prediction
from .trace import TICKS_HZ

MS = TICKS_HZ // 1000  # ticks per ms


def pred(starts, spans):
    return Prediction("t", "none", starts, [s + 1 for s in starts], 0.0, spans, {}, [], 0)


def measured(window_us=(0.0, 1000.0, 2000.0), extra=()):
    ev = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "x5v6 t"}}]
    for i, ts in enumerate(window_us):
        ev.append({"ph": "X", "pid": 1, "tid": 1, "name": f"Token {i} Window", "cat": "token", "ts": ts, "dur": 900.0, "args": {}})
    return {"traceEvents": ev + list(extra), "displayTimeUnit": "ms"}


def test_sim_events_clip_and_shift():
    starts = [0, 10 * MS, 20 * MS, 30 * MS]
    spans = [("cpu", 0, 5 * MS, "stage:a"),                 # before token 1: dropped
             ("pi", 8 * MS, 14 * MS, "7"),                  # straddles the start: clipped to 0..4 ms
             ("rsp", 12 * MS, 13 * MS, "3"),
             ("pi_fence", 15 * MS, 25 * MS, "blocked"),     # straddles the end: clipped to 5..10 ms
             ("isr", 25 * MS, 26 * MS, "weight_pi")]        # after: dropped
    ev, period = sim_events(pred(starts, spans), 1)
    assert period == pytest.approx(10_000.0)
    by_cat = {e["cat"]: e for e in ev}
    assert set(by_cat) == {"pi", "rsp", "pi_fence"}
    assert by_cat["pi"]["ts"] == 0.0 and by_cat["pi"]["dur"] == pytest.approx(4_000.0) and by_cat["pi"]["args"]["clipped"]
    assert by_cat["rsp"]["ts"] == pytest.approx(2_000.0) and not by_cat["rsp"]["args"]["clipped"]
    assert by_cat["pi_fence"]["tid"] == LANES["CPU wait"] and by_cat["pi_fence"]["dur"] == pytest.approx(5_000.0)
    assert all(e["pid"] == SIM_PID and e["args"]["source"] == "SIM-TICK" for e in ev)


def test_sim_events_needs_following_token():
    with pytest.raises(PerfettoError):
        sim_events(pred([0, MS], []), 1)


def test_measured_events_clip_and_label():
    extra = [{"ph": "X", "pid": 1, "tid": 4, "name": "DMA load 9", "cat": "pi", "ts": 900.0, "dur": 300.0, "args": {"load": 9}},
             {"ph": "i", "s": "t", "pid": 1, "tid": 4, "name": "slot 1 READY load 9", "cat": "slot", "ts": 1500.0, "args": {}},
             {"ph": "X", "pid": 1, "tid": 3, "name": "RSP x", "cat": "rsp", "ts": 2100.0, "dur": 10.0, "args": {}}]
    ev, period = measured_events(measured(extra=extra), 0)
    assert period == pytest.approx(1000.0)
    names = {e["name"] for e in ev}
    assert "DMA load 9" in names and "RSP x" not in names and "slot 1 READY load 9" not in names
    dma = next(e for e in ev if e["name"] == "DMA load 9")
    assert dma["ts"] == pytest.approx(900.0) and dma["dur"] == pytest.approx(100.0) and dma["args"]["clipped"]
    assert dma["args"]["load"] == 9 and all(e["pid"] == MEAS_PID and e["args"]["source"] == "MEAS-PHYS" for e in ev)
    ev1, _ = measured_events(measured(extra=extra), 1)
    inst = next(e for e in ev1 if e["ph"] == "i")
    assert inst["ts"] == pytest.approx(500.0)


def test_measured_events_needs_following_window():
    with pytest.raises(PerfettoError):
        measured_events(measured(window_us=(0.0,)), 0)


def test_combine_is_valid_json_with_two_labelled_processes(tmp_path):
    p = pred([0, 10 * MS, 20 * MS], [("pi", 10 * MS, 12 * MS, "1")])
    doc = combine(p, measured(), token=0, sim_label="freeze x", meas_label="cap y")
    path = write(tmp_path / "sub" / "t.json", doc)
    back = json.loads(path.read_text())
    names = {e["pid"]: e["args"]["name"] for e in back["traceEvents"] if e.get("name") == "process_name"}
    assert names[SIM_PID].startswith("SIM-TICK") and names[MEAS_PID].startswith("MEAS-PHYS")
    assert back["metadata"]["sim_period_ms"] == pytest.approx(10.0)
    assert back["metadata"]["meas_period_ms"] == pytest.approx(1.0)
    assert back["metadata"]["sim_minus_meas_ms"] == pytest.approx(9.0)
    sources = {(e["pid"], e["args"]["source"]) for e in back["traceEvents"] if e["ph"] in ("X", "i")}
    assert sources <= {(SIM_PID, "SIM-TICK"), (MEAS_PID, "MEAS-PHYS")}


def test_lanes_busy_ms_is_a_union_and_skips_enclosing_spans():
    extra = [{"ph": "X", "pid": 1, "tid": 1, "name": "stage a", "cat": "stage", "ts": 0.0, "dur": 300.0, "args": {}},
             {"ph": "X", "pid": 1, "tid": 1, "name": "cache b", "cat": "cache", "ts": 200.0, "dur": 300.0, "args": {}},
             {"ph": "X", "pid": 1, "tid": 1, "name": "wait RSP", "cat": "cpu_wait", "ts": 600.0, "dur": 100.0, "args": {}},
             {"ph": "X", "pid": 1, "tid": 1, "name": "layer-pass 1", "cat": "pass", "ts": 0.0, "dur": 900.0, "args": {}}]
    doc = combine(pred([0, 10 * MS, 20 * MS], []), measured(extra=extra), token=0, sim_label="a", meas_label="b")
    busy = lanes_busy_ms(doc, MEAS_PID)
    assert busy == {"CPU": pytest.approx(0.5), "CPU wait": pytest.approx(0.1)}


def test_lanes_busy_ms():
    p = pred([0, 10 * MS, 20 * MS], [("pi", 0, 2 * MS, "1"), ("pi", 3 * MS, 4 * MS, "2"), ("rsp", 0, MS, "5")])
    doc = combine(p, measured(), token=0, sim_label="a", meas_label="b")
    busy = lanes_busy_ms(doc, SIM_PID)
    assert busy["PI"] == pytest.approx(3.0) and busy["RSP"] == pytest.approx(1.0)


@pytest.mark.skipif(not calibration_available(CAP_ROOT), reason="Private calibration captures not mounted")
def test_real_tick_run_exports_expected_lanes():
    from .calibration import calibrate
    from .resim import TokenSim
    r = TokenSim(calibrate("p5_steady"), "none").run()
    doc = combine(r, measured(), token=1, sim_label="p5_steady baseline", meas_label="synthetic")
    busy = lanes_busy_ms(doc, SIM_PID)
    assert {"CPU", "PI", "RSP"} <= set(busy)
    # PI is the streaming bottleneck of the baseline: busy for most of the ~933 ms period, never more than the period.
    assert 0.5 * 933 < busy["PI"] <= doc["metadata"]["sim_period_ms"] + 1e-6
