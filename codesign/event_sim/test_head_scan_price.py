import pytest
from codesign.event_sim.head_scan_price import head_price, int4_bytes, TAIL_GROUPS, TAIL_MS


def test_reproduces_measured_tail_at_16k_d512():
    r = head_price(16384, 512)
    assert r['scaled_groups'] == TAIL_GROUPS and r['rsp_ms'] == pytest.approx(TAIL_MS)
    assert r['head_b_bytes'] == 1_056_768  # 1,057 KB


def test_head_b_bytes_and_d_only_touches_head_a():
    assert [int4_bytes(v, 128) for v in (8192, 12288)] == [528_384, 792_576]
    a, b = head_price(8192, 512), head_price(8192, 640)
    assert b['scaled_groups'] - a['scaled_groups'] == 8 and b['head_b_bytes'] == a['head_b_bytes'] and b['cpu_ms'] == a['cpu_ms']
    assert a['streamed_ms_q1'] > a['streamed_ms_obs'] > a['resident_ms']
