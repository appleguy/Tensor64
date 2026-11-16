"""CPU coverage for profile_parts.py (torch-profiler trace -> per-part time split).

Synthetic chrome traces with nested `MOD/*` ranges: every kernel must be attributed to its innermost
range exactly once, kernels outside every range must land in `outside-modules`, merging across traces
must preserve shares, and the CLI must write the JSON summary. Stdlib only, no torch.
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import profile_parts as P


def _range(name, ts, dur):
    return {"ph": "X", "cat": "cpu_op", "name": name, "ts": ts, "dur": dur, "tid": 1}


def _kernel(name, ts, dur):
    return {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "tid": 0}


def _trace():
    return [
        _range("MOD/block0", 0, 1000),
        _range("MOD/attention", 100, 200),
        _kernel("scaled_dot_product_attention", 100, 80),
        _kernel("rope_mul", 200, 60),
        _range("MOD/ffn", 400, 200),
        _kernel("swiglu_fused", 400, 100),
        _kernel("moe_index_select", 700, 50),          # block residual, not in a child range
        {"ph": "B", "name": "MOD/experts", "ts": 900, "tid": 1},   # B/E pair form
        _kernel("grouped_mm", 920, 40),
        {"ph": "E", "ts": 1000, "tid": 1},
        _kernel("adamw_foreach", 1500, 60),            # outside every MOD range
    ]


def _write(dirpath: Path, name: str, events) -> Path:
    p = dirpath / name
    p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return p


def test_attribution_is_innermost_and_exhaustive():
    with tempfile.TemporaryDirectory() as d:
        s = P.summarize_trace(_write(Path(d), "trace_step1.json", _trace()))
    by = {r["part"]: r for r in s["parts"]}
    assert set(by) == {"MOD/attention", "MOD/ffn", "MOD/block0", "MOD/experts", "outside-modules"}, by.keys()
    assert abs(by["MOD/attention"]["kernel_ms"] - 0.140) < 1e-9, by["MOD/attention"]
    assert abs(by["MOD/ffn"]["kernel_ms"] - 0.100) < 1e-9
    assert abs(by["MOD/block0"]["kernel_ms"] - 0.050) < 1e-9
    assert abs(by["MOD/experts"]["kernel_ms"] - 0.040) < 1e-9
    assert abs(by["outside-modules"]["kernel_ms"] - 0.060) < 1e-9
    assert abs(sum(r["kernel_ms"] for r in s["parts"]) - 0.390) < 1e-9
    assert abs(s["gpu_busy_frac_of_span"] - 0.390 / 1.560) < 1e-9
    assert by["MOD/attention"]["lever"].startswith("flash/sdpa")
    assert by["outside-modules"]["kernels"] == 1
    assert s["parts"][0]["part"] == "MOD/attention"          # ranked by time


def test_merge_across_traces_keeps_shares():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        a = _write(d, "trace_step1.json", _trace())
        b = _write(d, "trace_step2.json", _trace())
        sums = [P.summarize_trace(p) for p in P.collect([d])]
        assert len(sums) == 2
        merged = P.merge(sums)
    by = {r["part"]: r for r in merged["parts"]}
    assert abs(by["MOD/attention"]["share"] - 0.280 / 0.780) < 1e-9
    assert abs(merged["kernel_total_ms"] - 0.780) < 1e-9
    assert "MOD/experts" in P.render(merged)


def test_rejects_missing_kernels_and_bad_json():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for bad in (d / "a.json", d / "b.json"):
            try:
                P.summarize_trace(_write(d, bad.name, [_range("MOD/ffn", 0, 10)]))
            except P.TraceError:
                pass
            else:
                raise AssertionError("expected TraceError for a trace with no kernels")
        (d / "c.json").write_text("{not json", encoding="utf-8")
        try:
            P.summarize_trace(d / "c.json")
        except P.TraceError:
            pass
        else:
            raise AssertionError("expected TraceError for bad json")


def test_ac2g_async_attribution():
    events = [
        _range("MOD/optimizer_step", 10, 50),
        {"ph": "s", "cat": "ac2g", "id": 7, "ts": 20, "tid": 1},
        {"ph": "f", "cat": "ac2g", "id": 7, "ts": 5000, "tid": 0},
        _kernel("adamw_multi_tensor", 5000, 120),
    ]
    with tempfile.TemporaryDirectory() as d:
        s = P.summarize_trace(_write(Path(d), "trace_step1.json", events))
    by = {r["part"]: r for r in s["parts"]}
    assert "MOD/optimizer_step" in by, by.keys()
    assert abs(by["MOD/optimizer_step"]["kernel_ms"] - 0.120) < 1e-9
    assert abs(s["kernel_classes_ms"]["optimizer_adamw"] - 0.120) < 1e-9


def test_cli_writes_json():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        trace = _write(d, "trace_step1.json", _trace())
        out = d / "parts.json"
        assert P.main([str(trace), "--out", str(out)]) == 0
        got = json.loads(out.read_text(encoding="utf-8"))
        assert got["parts"][0]["part"] == "MOD/attention"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
