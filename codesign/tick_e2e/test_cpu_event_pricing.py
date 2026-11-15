import pytest
from types import SimpleNamespace as NS

from codesign.tick_e2e.cpu_event_pricing import TICKS_PER_MS, load_layers, measured_stall_ms, price_events, window_of
from codesign.tick_e2e.inventory import Quantity


def test_layer_csv_matches_token127_aggregates():
    L = load_layers()
    assert sum(r['rspq_write_n'] for r in L.values()) == 963 and sum(r['wb_n'] for r in L.values()) == 546
    assert sum(r['uncovered_ms'] for r in L.values()) == pytest.approx(501.7, abs=0.2)
    assert sum(measured_stall_ms(L).values()) == pytest.approx(270.5, abs=0.2)
    assert sum(r['rspq_write_ms'] + r['rspq_flush_ms'] for r in L.values()) == pytest.approx(3.016, abs=0.01)


def test_window_of():
    assert window_of('t1.p05.q.submit') == 'L2' and window_of('t0.load07.expert_address') == 'L7'
    assert window_of('t1.token.input_decode') == 'head' and window_of('t1.token.sample_t75') == 'post'
    assert window_of('t1.token.engram_apply') == 'L0' and window_of('t1.token.engram_projection.submit') == 'L0'
    assert window_of('t1.token.rank_b.submit') == 'tail_cmds' and window_of('t1.load02.shared') == 'L2'


def test_price_events_preserves_layer_total_and_leaves_waits_unpriced():
    L = load_layers()
    ev = [NS(id='t1.p%02d.q%d.submit' % (p, k), operation='rsp_submit', resources=('cpu',)) for p in (0, 1) for k in range(7)]
    ev.append(NS(id='t1.p00.attention.key0.wait', operation='rsp_syncpoint_wait', resources=()))
    base = {e.id: Quantity(0, 'cp0_tick', 'X', 's') for e in ev}
    out = price_events(ev, base, L)
    assert sum(out[e.id].value for e in ev[:14]) / TICKS_PER_MS == pytest.approx(L['L0']['rspq_write_ms'], abs=1e-3)
    assert out['t1.p00.attention.key0.wait'].value == 0


def test_head_post_pricing_maps_existing_groups_and_is_opt_in():
    from codesign.tick_e2e.head_post_pricing import head_post_ticks, price_head_post
    t = head_post_ticks()
    assert set(t) >= {'input_decode', 'logits_and_argmax', 'engram_cpu', 'engram_apply', 'router_input', 'router_next', 'final_norm_quant', 'head_rank_quant'}
    assert all(v[0] > 0 for v in t.values())
    ev = [NS(id='t1.token.logits_and_argmax', operation='logits_conversion', resources=('cpu',)),
          NS(id='t1.token.sample_t75', operation='sampler', resources=('cpu',)),
          NS(id='t1.token.runtime_end', operation='runtime_token_end', resources=('cpu',))]
    base = {e.id: Quantity(0, 'cp0_tick', 'X', 's') for e in ev}
    base['t1.token.sample_t75'] = Quantity(300000, 'cp0_tick', 'X', 's')
    out = price_head_post(ev, base)
    assert out['t1.token.logits_and_argmax'].value > 100000 and out['t1.token.sample_t75'].value == 300000
    assert out['t1.token.runtime_end'].value == 0
