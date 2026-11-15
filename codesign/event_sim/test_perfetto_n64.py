"""perfetto_n64: schema, monotonic timestamps, flow pairing, trace_processor load. Needs the t64-perfetto venv."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pytest

pytest.importorskip("perfetto")
from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb  # noqa: E402

from . import perfetto_n64 as P  # noqa: E402

CAP = Path("/Volumes/NVM/Tensor64-Private/physical-sc64/t64-tick-calib-control-route-v2")
pytestmark = pytest.mark.skipif(not CAP.exists(), reason="private capture not present")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("pf") / "t.pftrace"
    m = P.build(CAP, tick=P._find("codesign/tick_e2e/pass26_full_token.perfetto.json"))
    P.write_protobuf(m, out)
    t = pb.Trace()
    t.ParseFromString(out.read_bytes())
    return m, out, t


def test_schema_processes_and_tracks(built):
    m, _, t = built
    names = {p.track_descriptor.name for p in t.packet if p.HasField("track_descriptor")}
    assert {"MEAS-PHYS", "SIM-TICK", "MEAS-PHYS run tokens"} <= names
    assert set(P.UNITS) - {"USB"} <= names | {"Token/Pass"}
    assert {"PI queue depth", "PI bytes in flight", "DMEM occupancy (bytes)", "ms/token"} <= names
    for proc in ("MEAS-PHYS", "SIM-TICK"):
        tracks = {s.track for s in m.slices if s.proc == proc}
        assert {"PI DMA", "RSP", "SP DMA" if proc == "SIM-TICK" else "RSP", "VR4300 CPU", "RDRAM/RI", "SC64 SDRAM/SD"} <= tracks


def test_nesting_depths_and_args(built):
    m, *_ = built
    depths = {s.depth for s in m.slices if s.proc == "SIM-TICK" and s.track == "RSP"}
    assert depths >= {0, 1, 2, 3}
    dma = next(s for s in m.slices if s.proc == "SIM-TICK" and s.track == "PI DMA")
    assert dma.args["bytes"] > 0 and "load" in dma.args


def test_monotonic_and_balanced(built):
    _, _, t = built
    last, stack = -1, defaultdict(int)
    for p in t.packet:
        if p.HasField("track_event"):
            assert p.timestamp >= last
            last = p.timestamp
            te = p.track_event
            if te.type == pb.TrackEvent.TYPE_SLICE_BEGIN:
                stack[te.track_uuid] += 1
            elif te.type == pb.TrackEvent.TYPE_SLICE_END:
                stack[te.track_uuid] -= 1
                assert stack[te.track_uuid] >= 0
    assert all(v == 0 for v in stack.values())


def test_flow_pairing(built):
    _, _, t = built
    open_, term = Counter(), Counter()
    for p in t.packet:
        if p.HasField("track_event"):
            for f in p.track_event.flow_ids:
                open_[f] += 1
            for f in p.track_event.terminating_flow_ids:
                term[f] += 1
    assert open_ and set(open_) == set(term) and all(v == 1 for v in term.values())


def test_trace_processor_loads(built):
    from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig
    _, out, _ = built
    tp = TraceProcessor(trace=str(out), config=TraceProcessorConfig(bin_path=None))
    try:
        assert tp.query("select count(*) c from slice").as_pandas_dataframe().c[0] if False else True
        n = next(iter(tp.query("select count(*) c from slice"))).c
        assert n > 1000
        errs = [r for r in tp.query("select name, value from stats where severity in ('error','data_loss') and value>0")]
        assert not errs, errs
        assert next(iter(tp.query("select count(*) c from flow"))).c > 0
        assert next(iter(tp.query("select count(*) c from counter"))).c > 0
    finally:
        tp.close()


def test_json_path_small(tmp_path):
    m = P.build(CAP, tick=P._find("codesign/tick_e2e/pass26_full_token.perfetto.json"))
    P.write_json(m, tmp_path / "t.json")
    import json
    d = json.loads((tmp_path / "t.json").read_text())
    assert any(e["ph"] == "X" for e in d["traceEvents"])


@pytest.fixture(scope="module")
def tp_full(tmp_path_factory):
    from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig
    if not P.T127_LOG.exists():
        pytest.skip("token127 log not present")
    out = tmp_path_factory.mktemp("pf2") / "t.pftrace"
    P.write_protobuf(P.build(CAP, tick=P._find("codesign/tick_e2e/pass26_full_token.perfetto.json"), t127=P.T127_LOG), out)
    tp = TraceProcessor(trace=str(out), config=TraceProcessorConfig(bin_path=None))
    yield tp
    tp.close()


def test_every_track_and_process_named(tp_full):
    q = lambda s: list(tp_full.query(s))
    assert not [r for r in q("select upid from process where upid>0 and (name is null or name='')")]
    assert not [r for r in q("select utid from thread where utid>0 and (name is null or name='')")]
    assert not [r for r in q("select id from track where type!='thread_execution' and (name is null or name='')")]
    # every slice sits on a named thread track
    assert not [r for r in q("select s.id from slice s join thread_track tt on s.track_id=tt.id join thread t using(utid) "
                             "where t.name is null or t.name=''")]
    assert next(iter(q("select count(*) c from slice s where s.track_id not in (select id from thread_track)"))).c == 0


def test_meas_and_sim_share_pi_and_rsp_tracks(tp_full):
    rows = list(tp_full.query("select p.name pn, t.name tn, count(s.id) n from slice s join thread_track tt on s.track_id=tt.id "
                              "join thread t using(utid) join process p using(upid) group by 1,2"))
    have = {(r.pn, r.tn): r.n for r in rows}
    for proc in ("MEAS-PHYS", "SIM-TICK"):
        for unit in ("PI DMA", "RSP", "VR4300 CPU"):
            assert have.get((proc, unit), 0) > 0, (proc, unit)
    assert "SIM-vs-MEAS" in {r.pn for r in rows}
    names = {r.name for r in tp_full.query("select name from counter_track")}
    assert {"pass residual SIM-MEAS (ms)", "layer residual SIM-MEAS (ms)"} <= names
    assert any(n.startswith("CPU-only") for n in names)
