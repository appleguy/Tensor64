from codesign.tick_e2e.pass_stall_probe import excess, gate, window_cadence


def test_gate_and_excess():
    assert [round(x, 2) for x in gate([100.0, 200.0], [101.0, 198.0])] == [1.0, -1.0]
    assert excess({0: 57.0, 1: 33.0, 19: 146.8}, {0: 33.8, 1: 30.3}) == {0: 23.2, 1: 2.7}


def test_window_cadence():
    toks = [{'ticks_per_sec': 1000, 'total_ticks': 1000 + i // 16} for i in range(128)]
    assert [round(x, 6) for x in window_cadence({'tokens': toks})[:2]] == [1000.0, 1001.0]
