"""Exact-CP0-tick acceptance-1 tests plus acceptance-2 hold self replay."""
from pathlib import Path

import pytest
import simpy

from .engine import Machine, ModelError, OrderedTick, COMPLETE, ISR, CPU, ISSUE, replay_recorded
from .trace import TICKS_HZ, TraceError, load_trace, operation_graph, Record

ROOT = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures_stage_boundary")
SESSIONS = (
    "20261022T155408Z_g5l2_stage_s1",
    "20261022T160240Z_g5l2_stage_s2_attempt1",
    "20261022T161111Z_g5l2_stage_s3_attempt1",
)


def test_cpu_rsp_overlap_exact_ticks():
    m = Machine()
    m.start_cpu([("cpu", 100)])
    m.schedule_rsp("gemv", 10, 70)
    m.run()
    assert m.main_done == 100
    assert [(s.start, s.end) for s in m.spans if s.resource == "rsp"] == [(10, 80)]
    assert [(s.start, s.end) for s in m.spans if s.resource == "cpu"] == [(0, 100)]


def test_rsp_fifo_exact_ticks():
    m = Machine()
    m.schedule_rsp("a", 0, 11)
    m.schedule_rsp("b", 4, 7)
    m.run()
    assert [(s.name, s.start, s.end, s.wait) for s in m.spans] == [
        ("a", 0, 11, 0), ("b", 11, 18, 7)]
    assert m.waits["rsp"] == 7


def test_one_pi_dma_in_flight_and_not_silently_queued():
    m = Machine()
    m.schedule_pi("first", 0, 20)
    m.schedule_pi("second", 4, 6)
    with pytest.raises(ModelError, match="second weight PI"):
        m.run()


def test_sd_read_blocked_by_pi_cart_bus():
    m = Machine()
    m.schedule_pi("weights", 0, 17)
    m.schedule_sd("sector", 4, 7)
    m.run()
    assert [(s.resource, s.start, s.end, s.wait) for s in m.spans] == [
        ("pi", 0, 17, 0), ("sd", 17, 24, 13)]
    assert m.waits["sd_cart"] == 13


def test_three_slot_ring_and_consumption():
    m = Machine()
    for k in range(3):
        for state in ("LOADING", "LOADED", "READY"):
            m.slot_transition(k, state)
    with pytest.raises(ModelError, match="not free"):
        m.slot_transition(3, "LOADING")
    m.consume_slot(0)
    m.slot_transition(3, "LOADING")
    m.slot_transition(3, "LOADED")
    m.slot_transition(3, "READY")
    assert m._slot[0] == (3, "READY")


def test_isr_interrupt_preempts_cpu_exact_ticks():
    m = Machine()
    m.start_cpu([("cpu_main", 100)])
    m.interrupt_cpu("pi", 30, 11)
    m.run()
    assert m.main_done == 111
    assert [(s.start, s.end) for s in m.spans if s.resource == "cpu"] == [
        (0, 30), (41, 111)]
    assert [(s.start, s.end) for s in m.spans if s.resource == "isr"] == [(30, 41)]


def test_same_tick_priority_is_explicit():
    env = simpy.Environment()
    out = []
    def emit(label, priority):
        yield OrderedTick(env, 9, priority)
        out.append(label)
    for label, priority in (("issue", ISSUE), ("main", CPU), ("isr", ISR),
                            ("complete", COMPLETE), ("issue2", ISSUE)):
        env.process(emit(label, priority))
    env.run()
    assert out == ["complete", "isr", "main", "issue", "issue2"]


def test_same_tick_pi_completion_before_sd_issue():
    m = Machine()
    m.schedule_pi("weights", 0, 10)
    m.schedule_sd("sector", 10, 5)
    m.run()
    assert [(s.resource, s.start, s.end) for s in m.spans] == [
        ("pi", 0, 10), ("sd", 10, 15)]


def test_invalid_duration_rejected():
    m = Machine()
    with pytest.raises(ModelError):
        OrderedTick(m.env, 0.5)
    with pytest.raises(ModelError):
        OrderedTick(m.env, -1)


def test_unpaired_trace_rejected():
    with pytest.raises(TraceError, match="unpaired beginnings"):
        operation_graph([Record(0, "main", "FENCE_BEG", 1, "", 0)])


@pytest.mark.parametrize("session", SESSIONS)
def test_hold_session_self_replay_exact_ticks(session):
    from .calibration_inputs import calibration_csv
    p = calibration_csv(ROOT / session / "trace/p5_sd8_hold_steady.csv")
    if not p.is_file():
        pytest.skip(f"private capture not available: {p}")
    graph = load_trace(p)
    result = replay_recorded(graph)
    assert len(result.token_walls) == 4
    for op in graph.token_ops:
        assert result.token_walls[op.arg] == op.duration
    assert result.steady_ticks == graph.steady_ticks()
    assert result.invariant_ok
    assert result.replay_mode == "trace-anchored-self-consistency"
    assert abs(result.steady_ticks - graph.steady_ticks()) / graph.steady_ticks() <= .001
