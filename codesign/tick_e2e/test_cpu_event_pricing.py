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
    assert window_of('t1.token.sd_token_start') == 'head'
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


def test_console_op_stamps_price_only_elapsed_isolated_work():
    from codesign.tick_e2e.cpu_op_stamp_pricing import console_op_ticks, EVENT_OPS, EXCLUDED_OPS
    stamps = console_op_ticks()
    assert set(stamps) == set(EVENT_OPS) | {'head_rank_quant'}
    assert set(EXCLUDED_OPS) >= {'post_logits_head', 'post_logits_crc', 'post_status_update',
                                 'post_guard_check', 'post_heap_sample_aux', 'sampler_select'}
    # The 40.9 ms rank-head envelope contains RSP GEMVs and this 20.5 ms argmax.
    assert stamps['logits_and_argmax'][0] / TICKS_PER_MS == pytest.approx(20.5173333, abs=0.00002)
    assert stamps['sd_token_start'][0] / TICKS_PER_MS == pytest.approx(7.4844907, abs=0.00002)
    assert stamps['router_next'][0] / TICKS_PER_MS == pytest.approx(16.8746667, abs=0.00002)
    assert stamps['engram_cpu'][0] / TICKS_PER_MS == pytest.approx(2.963712, abs=0.00002)
    assert stamps['head_rank_quant'][0] / TICKS_PER_MS == pytest.approx(5.9649707, abs=0.00002)
    assert stamps['input_decode'][0] / TICKS_PER_MS == pytest.approx(0.3562773 + 0.0067733, abs=0.00002)
    assert not any(op in names for names in EVENT_OPS.values()
                   for op in ('post_logits_head', 'sampler_select', 'post_logits_crc'))


def test_console_op_stamps_are_opt_in_preserve_already_priced_sampler():
    from codesign.tick_e2e.cpu_op_stamp_pricing import add_sd_token_start, price_console_ops
    from codesign.tick_e2e.g3_recipe import compile_g3_reference
    orig = compile_g3_reference()
    augmented = add_sd_token_start(orig)
    by = {e.id: e for e in augmented.events}
    assert 'token.sd_token_start' not in {e.id for e in orig.events}
    assert by['token.sd_usb'].prerequisites == ('token.sd_token_start',)
    assert by['token.sd_token_start'].prerequisites == next(e.prerequisites for e in orig.events if e.id == 'token.sd_usb')

    names = ('sd_token_start', 'input_decode', 'router_input', 'router_next',
             'next_routes_published', 'engram_cpu', 'engram_apply', 'runtime_end',
             'final_norm_quant', 'head_rank_quant', 'logits_and_argmax',
             'sample_t75', 'history_observe')
    events = [NS(id='t1.token.' + n, operation='cpu', resources=('cpu',)) for n in names]
    prices = {e.id: Quantity(0, 'cp0_tick', 'X', 's') for e in events}
    prices['t1.token.sample_t75'] = Quantity(300000, 'cp0_tick', 'MEASURED', 's')
    actual = price_console_ops(events, prices)
    assert prices['t1.token.runtime_end'].value == 0  # unchanged when not opted in
    assert actual['t1.token.runtime_end'].value > 0
    assert actual['t1.token.sd_token_start'].value > 0
    assert actual['t1.token.sample_t75'].value == 300000
    assert all(actual['t1.token.' + n].value == 0
               for n in ('router_input', 'engram_apply'))
    assert actual['t1.token.head_rank_quant'].value > 0


def test_nested_op_overlap_is_union_not_sum():
    from codesign.tick_e2e.b7bk818.derive_op_overlap import covered_ticks
    assert covered_ticks(0, 100, [(20, 30), (25, 40), (90, 110)]) == 30
    assert covered_ticks(10, 20, [(0, 9), (21, 30)]) == 0


def test_console_stamps_and_analytic_head_pricing_are_exclusive():
    from codesign.tick_e2e.compare_pi_timeline import replay_phases
    with pytest.raises(ValueError, match='alternate price sources'):
        replay_phases(False, 255, head_post=True, cpu_op_stamps=True)
