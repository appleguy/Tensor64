"""Synthetic fixtures modeled on edge_capture.h's T64EDGE serializer.

These are parser tests, not physical measurements or validation evidence.
"""
from dataclasses import replace
import hashlib
import pytest

from codesign.event_sim.g3_edges import (Capture, Heldout, Provenance, TraceError,
                                        ingest, validation_gate)


def fixture(*, run='fixture', origin='fixture', timer=0, shift=0):
    rows = [(4294967290,65,7,0,0), (4294967294,3,0,0,1),
            (1,4,0,0,1), (2,67,7,0,1), (3,10,4,0,0),
            (8,11,4,0,0)]
    lines = ['T64BENCH,G3_PROFILE_TOTAL,tokens=128,total_ticks=600000000,sd_ticks=10,engram_ticks=10,model_ticks=10',
             f'T64EDGE,CONFIG,capture=1,timer={timer}',
             f'T64EDGE,META,timer={timer},main=3,irq=3,lost_main=0,lost_irq=0']
    for tick, event, ident, detail, irq in rows:
        lines.append(f'T64EDGE,COUNT,src={irq},event={event},count=1')
    for tick, event, ident, detail, irq in rows:
        lines.append(f'T64EDGE,EVENT,tick={(tick+shift) % 2**32},event={event},id={ident},detail={detail},irq={irq}')
    data = ('\n'.join(lines)+'\n').encode()
    p = Provenance(run, 'a'*64, hashlib.sha256(data).hexdigest(), 127,
                   'ON' if timer else 'OFF', origin, 'edge-v1-cache-filtered')
    return data, p


def resign(data, p):
    return replace(p, trace_sha256=hashlib.sha256(data).hexdigest())


def test_ingest_wrap_and_wall_semantics():
    data, p = fixture()
    cap = ingest(data, p)
    assert cap.provenance == p and cap.event_count == 6 and cap.duration_ticks == 14
    summary = cap.summarize()
    assert summary['shared_issue_to_idle_observed']['total_ms'] == pytest.approx(8*1000/46_875_000)
    assert summary['irq_observed']['total_ms'] == pytest.approx(3*1000/46_875_000)
    assert summary['rspq_wait_wall']['total_ms'] == pytest.approx(5*1000/46_875_000)
    assert all('busy' not in name for name in summary)


def test_reject_loss_truncation_mismatch_and_ambiguous_wrap():
    data, p = fixture()
    for corrupt in (data.replace(b'lost_main=0', b'lost_main=1'),
                    data.replace(b'count=1', b'count=2', 1),
                    data.replace(b',id=7,detail=0,irq=1', b',id=8,detail=0,irq=1'),
                    data.replace(b'event=67,id=7', b'event=69,id=7'),
                    data.replace(b'tick=8,event=11', b'tick=2147483642,event=11'),
                    data.replace(b'capture=1', b'capture=0')):
        with pytest.raises(TraceError):
            ingest(corrupt, resign(corrupt, p))
    with pytest.raises(TraceError, match='SHA256'):
        ingest(data+b'changed', p)
    with pytest.raises(TraceError, match='ROM'):
        ingest(data, replace(p, rom_sha256=''))
    with pytest.raises(TraceError, match='mode'):
        ingest(data, replace(p, mode='ON'))


def test_allow_only_documented_count_elision():
    data, p = fixture()
    data = data.replace(b'T64EDGE,COUNT,src=0,event=65,count=1\n',
                        b'T64EDGE,COUNT,src=0,event=65,count=1\nT64EDGE,COUNT,src=0,event=16,count=99\nT64EDGE,COUNT,src=1,event=69,count=5\n')
    assert ingest(data, resign(data,p)).event_count == 6
    with pytest.raises(TraceError, match='COUNT'):
        ingest(data, replace(resign(data,p), serializer='edge-v1'))


def test_validation_fails_closed_and_disjoint():
    # Physical origin is merely attested here for exercising the gate; these
    # synthetic data are not measurements and must not be shipped as such.
    captures = [ingest(*fixture(run=f'test-{i}', origin='physical', shift=i)) for i in range(5)]
    hold = [Heldout(c, 100, 100) for c in captures[1:4]]
    assert validation_gate(captures[:1], hold) == 'HELD-OUT-VALIDATED'
    for calibration, panel in [([], hold), (captures[:1], hold[:2]),
        (captures[:1], [Heldout(captures[0],100,100)] + hold[:2]),
        (captures[:1], [replace(hold[0], predicted_ms=103.01)] + hold[1:]),
        (captures[:1], [replace(hold[0], predicted_ms=float('nan'))] + hold[1:])]:
        with pytest.raises(TraceError): validation_gate(calibration, panel)
    data, p = fixture()
    with pytest.raises(TraceError, match='physical'):
        validation_gate([ingest(data, p)], hold)
    forged = replace(captures[1], intervals=())
    with pytest.raises(TraceError):
        validation_gate(captures[:1], [Heldout(forged,100,100)] + hold[1:])
    same_trace = replace(captures[1], provenance=replace(captures[1].provenance, run_id='different'))
    with pytest.raises(TraceError, match='duplicate'):
        validation_gate([captures[1]], [Heldout(same_trace,100,100)] + hold[1:])


def test_legacy_panel_cannot_promote_without_provenance(monkeypatch):
    from types import SimpleNamespace
    from codesign.event_sim import g3_sim
    monkeypatch.setattr(g3_sim, 'simulate', lambda *args, **kwargs: SimpleNamespace(total_ms=100.0))
    status, scores = g3_sim.score_heldouts({key: 100.0 for key in g3_sim.HOLDOUT_CONFIGS}, cpu_scale=1)
    assert all(v['error_pct'] == 0 for v in scores.values())
    assert status == 'EXTRAPOLATED'


def test_gate_requires_measured_profile_and_distinct_trace():
    captures = [ingest(*fixture(run=f'physical-{i}', origin='physical', shift=i)) for i in range(4)]
    data, p = fixture(run='no-summary', origin='physical', shift=4)
    data = b'\n'.join(x for x in data.split(b'\n') if not x.startswith(b'T64BENCH,G3_PROFILE_TOTAL,'))
    c = ingest(data, resign(data, p))
    assert c.measured_ms_per_token is None
    with pytest.raises(TraceError, match='profile total'):
        validation_gate(captures[:1], [Heldout(c, 100, 100)] + [Heldout(x,100,100) for x in captures[2:4]])
    with pytest.raises(TraceError, match='profile total'):
        validation_gate(captures[:1], [Heldout(captures[1],100,99)] + [Heldout(x,100,100) for x in captures[2:4]])
