from collections import Counter

from codesign.pipeline.recurrent_hot_loop import SOURCE, hot_trace, price


def test_linked_strip_source_lowering():
    trace = hot_trace(SOURCE.read_text())
    assert Counter(e.instruction.op for e in trace) == {
        "lqv": 16, "lpv": 128, "vmacf": 128, "addiu": 1
    }
    assert sorted(e.address for e in trace if e.instruction.op == "lpv") == list(range(0x400, 0x800, 8))
    assert all(e.memory_bytes == 8 for e in trace if e.instruction.op == "lpv")


def test_pairing_over_static_roof():
    result = price(trace=True)
    assert result["hot_strip_ideal_cycles"] == 145
    assert result["lane_macs"] == 1024
    for p in result["profiles"].values():
        assert p["cycles"] == 150
        assert p["dual"] == 123
        assert len(p["issue"]) == p["instructions"] == 273
        assert sum(1 for row in p["issue"] if "vmacf" in row["op"]) == 128
