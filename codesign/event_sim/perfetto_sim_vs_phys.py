"""One Perfetto trace with the Tick prediction (SIM-TICK) beside a measured capture (MEAS-PHYS).

Both sides are clipped to one token period (TOKEN_BEG of token `t` to TOKEN_BEG of token `t+1`) and shifted so that the
period starts at 0 ms, so the viewer shows where the two schedules diverge. Chrome Trace Event JSON opens in
https://ui.perfetto.dev. The measured side is the verifier's own `trace/<case>.json`; nothing is re-derived from raw events.
The SIM side reads only `Prediction.token_starts` and `Prediction.operation_spans`; it never feeds back into Tick.

Labels stay separate: process 1 is SIM-TICK, process 2 is MEAS-PHYS, and every event carries `args.source`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .trace import TICKS_HZ

# Same lane ids as the verifier's measured trace (experiments/t64_quality/verify_heldout_x5_v6.py TID).
LANES = {"CPU": 1, "ISR": 2, "RSP": 3, "PI": 4, "SD": 5, "CPU wait": 6}
SIM_PID, MEAS_PID = 1, 2
# Tick span kind -> lane. Everything else (blocked waits) goes to the CPU wait lane.
_SIM_LANE = {"cpu": "CPU", "isr": "ISR", "rsp": "RSP", "pi": "PI", "sd": "SD"}


class PerfettoError(ValueError):
    pass


def _meta(pid: int, process: str, sort_index: int) -> list[dict]:
    out = [{"ph": "M", "pid": pid, "name": "process_name", "args": {"name": process}},
           {"ph": "M", "pid": pid, "name": "process_sort_index", "args": {"sort_index": sort_index}}]
    for name, tid in LANES.items():
        out.append({"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": name}})
    return out


def sim_events(prediction, token: int, *, ticks_hz: int = TICKS_HZ) -> tuple[list[dict], float]:
    """Tick spans clipped to the period of `token`, ts in us from its start. Returns (events, period_us)."""
    starts = prediction.token_starts
    if not 0 <= token < len(starts) - 1:
        raise PerfettoError(f"token {token} has no following token start in the prediction ({len(starts)} starts)")
    lo, hi = starts[token], starts[token + 1]
    us = lambda t: (t - lo) * 1e6 / ticks_hz
    events = []
    for kind, s, e, label in prediction.operation_spans:
        s2, e2 = max(s, lo), min(e, hi)
        if e2 <= s2:
            continue
        lane = _SIM_LANE.get(kind, "CPU wait")
        name = f"{kind} {label}" if kind in ("pi", "rsp", "sd") else (label if kind == "cpu" else f"{kind}")
        events.append({"ph": "X", "pid": SIM_PID, "tid": LANES[lane], "name": name, "cat": kind,
                       "ts": us(s2), "dur": us(e2) - us(s2),
                       "args": {"source": "SIM-TICK", "clipped": s2 != s or e2 != e}})
    return events, (hi - lo) * 1e6 / ticks_hz


def measured_events(trace: dict | list, token: int) -> tuple[list[dict], float]:
    """Verifier trace events clipped to the period of the `token`-th Token window (0-based position in the capture)."""
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    wins = sorted((e for e in events if e.get("cat") == "token" and e.get("ph") == "X"), key=lambda e: e["ts"])
    if not 0 <= token < len(wins) - 1:
        raise PerfettoError(f"capture has {len(wins)} token windows; need one after position {token}")
    lo, hi = wins[token]["ts"], wins[token + 1]["ts"]
    out = []
    for e in events:
        if e.get("ph") == "M":
            continue
        ts = e["ts"]
        if e["ph"] == "i":
            if lo <= ts < hi:
                out.append({**e, "pid": MEAS_PID, "ts": ts - lo, "args": {**e.get("args", {}), "source": "MEAS-PHYS"}})
            continue
        end = ts + e.get("dur", 0.0)
        s2, e2 = max(ts, lo), min(end, hi)
        if e2 <= s2:
            continue
        out.append({**e, "pid": MEAS_PID, "ts": s2 - lo, "dur": e2 - s2,
                    "args": {**e.get("args", {}), "source": "MEAS-PHYS", "clipped": s2 != ts or e2 != end}})
    return out, hi - lo


def combine(prediction, measured_trace: dict | list, *, token: int = 1, sim_label: str, meas_label: str,
            ticks_hz: int = TICKS_HZ) -> dict:
    """Chrome Trace Event JSON object: SIM-TICK process, MEAS-PHYS process, and the period lengths in metadata."""
    sim, sim_period = sim_events(prediction, token, ticks_hz=ticks_hz)
    meas, meas_period = measured_events(measured_trace, token)
    return {"traceEvents": _meta(SIM_PID, f"SIM-TICK predicted: {sim_label}", 0) + sim
            + _meta(MEAS_PID, f"MEAS-PHYS captured: {meas_label}", 1) + meas,
            "displayTimeUnit": "ms",
            "metadata": {"token_position": token, "sim_period_ms": sim_period / 1000.0,
                         "meas_period_ms": meas_period / 1000.0,
                         "sim_minus_meas_ms": (sim_period - meas_period) / 1000.0,
                         "note": "SIM and MEAS-PHYS are separate processes; times are from each side's own token start."}}


def write(path: str | Path, doc: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc) + "\n")
    return p


def lanes_busy_ms(doc: dict, pid: int) -> dict[str, float]:
    """Union of X-event time per lane for one process, in ms. Enclosing spans (cat token, pass) are skipped and measured
    cpu_wait events count on the "CPU wait" lane, so SIM-TICK and MEAS-PHYS numbers are comparable."""
    names = {t: n for n, t in LANES.items()}
    spans: dict[str, list[tuple[float, float]]] = {}
    for e in doc["traceEvents"]:
        if e.get("pid") != pid or e.get("ph") != "X" or e.get("cat") in ("token", "pass"):
            continue
        lane = "CPU wait" if e.get("cat") == "cpu_wait" else names.get(e["tid"], str(e["tid"]))
        spans.setdefault(lane, []).append((e["ts"], e["ts"] + e["dur"]))
    busy: dict[str, float] = {}
    for lane, iv in spans.items():
        total, cur_s, cur_e = 0.0, None, None
        for s0, e0 in sorted(iv):
            if cur_e is None or s0 > cur_e:
                if cur_e is not None:
                    total += cur_e - cur_s
                cur_s, cur_e = s0, e0
            else:
                cur_e = max(cur_e, e0)
        if cur_e is not None:
            total += cur_e - cur_s
        busy[lane] = total / 1000.0
    return busy
