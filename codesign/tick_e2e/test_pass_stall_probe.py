from codesign.tick_e2e.pass_stall_probe import excess, gate, window_cadence


def test_gate_and_excess():
    assert [round(x, 2) for x in gate([100.0, 200.0], [101.0, 198.0])] == [1.0, -1.0]
    assert excess({0: 57.0, 1: 33.0, 19: 146.8}, {0: 33.8, 1: 30.3}) == {0: 23.2, 1: 2.7}


def test_window_cadence():
    toks = [{'ticks_per_sec': 1000, 'total_ticks': 1000 + i // 16} for i in range(128)]
    assert [round(x, 6) for x in window_cadence({'tokens': toks})[:2]] == [1000.0, 1001.0]


def test_parse_ps_and_light_pass_line():
    from codesign.tick_e2e.pass_probe import parse, parse_ps
    log = 'T64PS,tok=3,pass=1,e0=46875,e1=93750,e2=0,e3=0,e4=0,e5=140625,e6=46900\nT64PASS,win=0,tok0=0,pass=0,n=16,wall=46875'
    import pytest
    got = parse_ps(log)[(3, 1)]
    assert got[:6] == [1.0, 2.0, None, None, None, 3.0] and got[6] == pytest.approx(1.000533)
    assert parse(log)[0][(0, 0)]['wall_ms'] == 1.0 / 16
