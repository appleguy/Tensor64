"""Physical hold trace resource conformance (self replay, never predictive)."""
from pathlib import Path

import pytest

from .perfetto_overlay import export_trace_overlay
from .resource_replay import replay_resources
from .calibration_inputs import calibration_csv
from .test_engine import ROOT, SESSIONS
from .trace import load_trace


@pytest.mark.parametrize("session", SESSIONS)
def test_all_hold_resource_intervals_match_cp0_exactly(session):
    p = calibration_csv(ROOT / session / "trace/p5_sd8_hold_steady.csv")
    if not p.is_file():
        pytest.skip(f"missing private capture: {p}")
    graph = load_trace(p)
    result = replay_resources(graph)
    assert result.main_wall_ticks == result.modeled_main_wall_ticks
    assert result.matched_intervals == 718
    assert result.pi_sd_nonoverlap


def test_overlay_tracks_are_provenance_separated(tmp_path):
    p = calibration_csv(ROOT / SESSIONS[0] / "trace/p5_sd8_hold_steady.csv")
    if not p.is_file():
        pytest.skip("private capture unavailable")
    g = load_trace(p)
    result = replay_resources(g)
    output = tmp_path / "overlay.json"
    summary = export_trace_overlay(g, result, output)
    assert summary["measured_intervals"] > 0
    assert summary["sim_intervals"] > 0
    import json
    events = json.loads(output.read_text())
    assert set(e["args"]["tensor64.provenance"] for e in events
               if e["ph"] == "M" and e["name"] == "process_name") == {
                   "MEASURED-PHYS", "SIM_SELF_REPLAY"
               }
    assert any(e["ph"] == "X" and e["pid"] == 1 for e in events)
    assert any(e["ph"] == "X" and e["pid"] == 2 for e in events)
