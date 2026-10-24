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
                         OUT=frozen_path, ROMS={"fast": ("rom", "aaaa", True),
                                                "ctrl": ("rom", "bbbb", False)})
    monkeypatch.setattr(pf, "_freeze_inputs", lambda name: (fz, 0.75, "sha"))
    def fake_cal(case, *, capture_root, sessions):
        return SimpleNamespace(case=case, input_paths=[tmp_path / sessions[0]])
    monkeypatch.setattr(pf, "calibrate", fake_cal)
    monkeypatch.setattr(pf, "router_calibration", lambda a, b: {})
    monkeypatch.setattr(pf, "RouterPlacement", lambda *a, **k: object())
    monkeypatch.setattr(pf, "scaled", lambda c, r: c)
    monkeypatch.setattr(pf, "TokenSim",
                        lambda c, p, **kwargs: SimpleNamespace(run=lambda: _pred(c.case)))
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
    receipt = {"status": "completed", "physical_upload_performed": True,
               "physical_measurement_taken": True, "strict_report": "strict.json",
               "rom_sha256": "a" * 64}
    manifest_in = {"rom_sha256": "a" * 64, "case_ids": list(cases),
                   "pi_fast": {"enabled": True}}
    strict = {"passed": True, "errors": [], "cases": dict.fromkeys(cases, {})}
    (capture / "run_receipt.json").write_text(json.dumps(receipt))
    (capture / "manifest.json").write_text(json.dumps(manifest_in))
    (capture / "strict.json").write_text(json.dumps(strict))
    out = tmp_path / "out"
    results = pf.export_freeze("a2_pifast_v2_passend", out, capture=capture)
    assert len(results) == 4
    traces = list(out.glob("*.json"))
    assert len(traces) == 9  # four SIM, four SIM-vs-MEAS, one pinned bundle manifest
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
    manifest = json.loads((out / "a2_pifast_v2_passend.perfetto_manifest.json").read_text())
    assert len(manifest["traces"]) == 8
    assert {tuple(t["sources"]) for t in manifest["traces"]} == {
        ("SIM-TICK",), ("SIM-TICK", "MEAS-PHYS")}
    assert manifest["capture_provenance"]["capture_rom_sha256"] == "a" * 64
    assert both["metadata"]["capture_verification"].startswith("completed physical")
    receipt["status"] = "failed"
    (capture / "run_receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(pf.FreezeTraceError, match="not a completed physical run"):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "failed-cap", capture=capture)
    assert not (tmp_path / "failed-cap").exists()
    receipt["status"] = "completed"
    (capture / "run_receipt.json").write_text(json.dumps(receipt))
    manifest_in["rom_sha256"] = "b" * 64
    (capture / "manifest.json").write_text(json.dumps(manifest_in))
    with pytest.raises(pf.FreezeTraceError, match="ROM does not match"):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "wrong-rom", capture=capture)
    assert not (tmp_path / "wrong-rom").exists()
    manifest_in["rom_sha256"] = "a" * 64
    manifest_in["pi_fast"]["enabled"] = False
    (capture / "manifest.json").write_text(json.dumps(manifest_in))
    with pytest.raises(pf.FreezeTraceError, match="PI mode disagrees"):
        pf.export_freeze("a2_pifast_v2_passend", tmp_path / "wrong-pi", capture=capture)
    assert not (tmp_path / "wrong-pi").exists()
    manifest_in["pi_fast"]["enabled"] = True
    (capture / "manifest.json").write_text(json.dumps(manifest_in))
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


def test_generic_freeze_writer_is_default_and_idempotent(tmp_path):
    """Future freeze authors pass their frozen run records directly, without an adapter."""
    import hashlib
    run = pf.FreezeRun("p5_steady", "ctrl", _pred(), 10.0, {"policy": "none"})
    out = tmp_path / "bundle"
    first = pf.publish_freeze_runs("new_freeze", [run], out)
    assert len(first) == 1
    events = json.loads(first[0].path.read_text())["traceEvents"]
    assert all(e["args"]["source"] == "SIM-TICK" for e in events if e["ph"] == "X")
    manifest = json.loads((out / "new_freeze.perfetto_manifest.json").read_text())
    assert manifest["source"] == "SIM-TICK" and manifest["capture_source"] is None
    assert manifest["traces"][0]["sha256"] == hashlib.sha256(first[0].path.read_bytes()).hexdigest()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    pf.publish_freeze_runs("new_freeze", [run], out)
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    assert before == after
    with pytest.raises(pf.FreezeTraceError, match="frozen"):
        pf.publish_freeze_runs("new_freeze", [pf.FreezeRun("p5_steady", "ctrl", _pred(), 11.0)],
                               tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()
    with pytest.raises(pf.FreezeTraceError, match="source/provenance"):
        pf.publish_freeze_runs("wrong_source", [pf.FreezeRun(
            "p5_steady", "ctrl", _pred(), 10.0, {"source": "MEAS-PHYS"})],
            tmp_path / "wrong-source")
    assert not (tmp_path / "wrong-source").exists()
    with pytest.raises(pf.FreezeTraceError, match="prediction case"):
        pf.publish_freeze_runs("wrong_case", [pf.FreezeRun(
            "p5_sd8_hold_steady", "ctrl", _pred(), 10.0)],
            tmp_path / "wrong-case")
    assert not (tmp_path / "wrong-case").exists()
    with pytest.raises(pf.FreezeTraceError, match="different trace"):
        pf.publish_freeze_runs("new_freeze", [pf.FreezeRun(
            "p5_steady", "ctrl", _pred(), 10.0, {"policy": "different"})], out)
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}


def test_reject_bad_names_and_other_checkout_frozen_paths(tmp_path):
    run = pf.FreezeRun("p5_steady", "ctrl", _pred(), 10.0)
    with pytest.raises(pf.FreezeTraceError, match="identifier"):
        pf.publish_freeze_runs("../escape", [run], tmp_path)
    with pytest.raises(pf.FreezeTraceError, match="identifier"):
        pf.publish_freeze_runs("freeze", [pf.FreezeRun("../escape", "ctrl", _pred(), 10)], tmp_path)
    with pytest.raises(pf.FreezeTraceError, match="duplicate"):
        pf.publish_freeze_runs("freeze", [run, run], tmp_path / "duplicate")
    for path in (tmp_path / "other-worktree/codesign/event_sim/frozen/new",
                 tmp_path / "other-worktree/codesign/event_sim_freezes/new"):
        with pytest.raises(pf.FreezeTraceError, match="protected"):
            pf._safe_output(path)


def test_future_freeze_scripts_must_call_default_publisher():
    """Legacy two frozen scripts remain immutable; new scripts must emit Perfetto by default."""
    import ast
    legacy = {"a2_pifast_v1", "a2_pifast_v2_passend"}
    folder = pf.ROOT / "codesign/event_sim_freezes"
    for script in folder.glob("*/freeze.py"):
        if script.parent.name in legacy:
            continue
        tree = ast.parse(script.read_text(encoding="utf8"))
        assert any(isinstance(node, ast.Call)
                   and (getattr(node.func, "id", None) == "publish_freeze_runs"
                        or getattr(node.func, "attr", None) == "publish_freeze_runs")
                   for node in ast.walk(tree)), f"new freeze must publish Perfetto SIM by default: {script}"




@pytest.mark.skipif(
    not Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/"
             "20261022T222735Z_a2f_r1/run_receipt.json").exists()
    or not Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/"
                "20261024T064738Z_a2f_r3b/run_receipt.json").exists(),
    reason="private A2 fast-PI completed and failed capture receipts not mounted",
)
def test_real_failed_a2_capture_cannot_be_labelled_meas_phys():
    root = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures")
    fz, _, _ = pf._freeze_inputs("a2_pifast_v2_passend")
    bad = root / "20261024T064738Z_a2f_r3b"
    assert (bad / "trace" / "p5_steady.json").is_file()
    with pytest.raises(pf.FreezeTraceError, match="not a completed physical run"):
        pf._verified_capture(fz, bad, "fast")
    good = root / "20261022T222735Z_a2f_r1"
    measured, provenance = pf._verified_capture(fz, good, "fast")
    assert set(fz.CASES) <= set(measured)
    assert provenance["capture_rom_sha256"].startswith("accaf187")
    with pytest.raises(pf.FreezeTraceError, match="ROM does not match"):
        pf._verified_capture(fz, good, "ctrl")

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
