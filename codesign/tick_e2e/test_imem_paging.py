import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import imem_paging as ip


@pytest.fixture(scope="module")
def model():
    return ip.ImemPageModel()


def test_fit_reproduces_each_receipt_median_within_measured_band(model):
    for mode in ("halted", "running"):
        for measured in model.measurements_for(mode):
            predicted = model.fit(mode).predict_ticks(measured.size_bytes)
            assert measured.min_ticks <= predicted <= measured.max_ticks, (
                mode,
                measured,
            )


def test_coefficients_and_labels(model):
    halted = model.fit("halted")
    running = model.fit("running")
    assert halted.fixed_ticks > 0 and halted.ticks_per_byte > 0
    assert running.fixed_ticks > 0 and running.ticks_per_byte > 0
    assert halted.receipts == (ip.PAGE_RECEIPT_REL,)
    assert ip.DMA_RECEIPT_REL in running.receipts
    cost = model.load_cost(2305)
    assert cost.requested_bytes == 2305
    assert cost.padded_bytes == 2312
    assert ip.EVIDENCE in cost.evidence
    assert set(cost.receipts) == {ip.PAGE_RECEIPT_REL, ip.DMA_RECEIPT_REL}
    assert cost.total_ms == pytest.approx(cost.total_ticks * ip.TICK_MS)


def test_round_up_is_flat_for_unaligned():
    for n in range(0, 17):
        assert ip.round_up_8(n) == max(8, -(-n // 8) * 8)
    assert ip.round_up_8(4097) == 4104


def test_competition_penalties_interpolate(model):
    base = model.load_cost(1024)
    dmem = model.load_cost(1024, concurrent_dmem_dma=True)
    pi = model.load_cost(1024, concurrent_pi=True)
    lo = model.load_cost(512, concurrent_dmem_dma=True).dmem_penalty_ticks
    hi = model.load_cost(2048, concurrent_dmem_dma=True).dmem_penalty_ticks
    assert min(lo, hi) < dmem.dmem_penalty_ticks < max(lo, hi)
    assert "interpolated" in dmem.dmem_label
    assert dmem.total_ticks > base.total_ticks
    assert pi.total_ticks > base.total_ticks
    small = model.load_cost(256, concurrent_dmem_dma=True)
    assert small.dmem_label.startswith("SIM clamped")


def test_schedule_worked_example(model):
    segments = {"p1": 2304, "p2": 2304}
    layout = [ip.Window("w", 0, 2304)]
    no_overlap = [ip.PageLoad("p1", "w"), ip.PageLoad("p2", "w")]
    result = ip.predict_exposed_stall(segments, layout, no_overlap, model=model)
    cost = model.load_cost(2304).total_ticks
    assert result.exposed_ticks == pytest.approx(2 * cost)
    full = [
        ip.PageLoad("p1", "w", issued_ahead=True, overlap_ticks=cost),
        ip.PageLoad("p2", "w", issued_ahead=True, overlap_ticks=cost),
    ]
    full_result = ip.predict_exposed_stall(segments, layout, full, model=model)
    assert full_result.exposed_ticks == 0
    assert full_result.exposed_ms_per_token == 0
    assert full_result.evidence == ip.EVIDENCE


def test_rejections(model):
    segments = {"p": 2304, "big": 4096}
    layout = [ip.Window("w", 0, 2304)]
    with pytest.raises(ip.ImemPageError):
        ip.predict_exposed_stall(
            segments, layout, [ip.PageLoad("big", "w")], model=model
        )
    with pytest.raises(ip.ImemPageError):
        ip.predict_exposed_stall(
            segments,
            [ip.Window("a", 0, 2048), ip.Window("b", 1024, 1024)],
            [ip.PageLoad("p", "a")],
            model=model,
        )
    with pytest.raises(ip.ImemPageError):
        ip.predict_exposed_stall(
            segments,
            [ip.Window("x", 0, 2304, executing=True)],
            [ip.PageLoad("p", "x")],
            model=model,
        )
    with pytest.raises(ip.ImemPageError):
        ip.predict_exposed_stall(
            segments, layout, [ip.PageLoad("p", "nope")], model=model
        )


def test_code_size_net(model):
    segments = [2304, 2304]
    result = ip.code_size_net(1000, 900, segments, calls_per_token=100, model=model)
    paging = 2 * model.load_cost(2304).total_ticks
    assert result.break_even_calls == pytest.approx(paging / 100)
    assert result.net_ms_per_token == pytest.approx((100 * 100 - paging) * ip.TICK_MS)
    slow = ip.code_size_net(900, 1000, segments, calls_per_token=100, model=model)
    assert slow.net_ms_per_token < 0


def test_price_graph_prices_pager_loads_against_raw_dpc_run():
    import json
    from codesign.tick_e2e.event_ir import Event, Graph
    from codesign.tick_e2e.inventory import Quantity
    from codesign.tick_e2e.service_catalog import price_graph

    def ev(i, size):
        return Event(i, 'imem_page_load', (), ('rsp',), 'benchmarks/n64/rsp_imem_paging/rsp_pages.S',
                     service_ref='imem_page_load', size=Quantity(size, 'byte', 'DECLARED', 'test'))

    sizes = (1024, 2048, 3072)
    graph = Graph(tuple(ev('page%d' % s, s) for s in sizes))
    # Without the explicit profile the load stays unpriced.
    assert len(price_graph(graph).unpriced) == 3
    pricing = price_graph(graph, imem_profile='resident-pager')
    assert not pricing.unpriced
    raw = json.loads(open('codesign/tick_e2e/imem_paging_console_20261111.json').read())['per_size_dpc']
    for s in sizes:
        measured_ticks = raw['%dB' % s]['load_dpc']['median'] * 5754 / 7615
        predicted = pricing.prices['page%d' % s].value
        assert abs(predicted - measured_ticks) / measured_ticks < 0.03, (s, predicted, measured_ticks)


def test_exposed_stall_accepts_pager_mode():
    from codesign.tick_e2e.imem_paging import PageLoad, Window, default_model, predict_exposed_stall
    layout = [Window('w0', 0, 3072)]
    res = predict_exposed_stall({'seg': 2048}, layout, [PageLoad('seg', 'w0', mode='pager')])
    assert abs(res.exposed_ticks - default_model().load_cost(2048, 'pager').total_ticks) < 1e-6
