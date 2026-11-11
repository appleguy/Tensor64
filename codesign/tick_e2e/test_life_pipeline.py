from .cpsat import solve
from .life_pipeline import build_life_pipeline
from .replay import replay


def test_life_buffer_depth_and_tick_replay():
    kw = dict(tiles=2, pack=8, dma_in=4, rsp=20, dma_out=4, scatter=6,
              prefetch_distance=1)
    results = []
    for depth in (1, 2):
        graph, prices = build_life_pipeline(buffer_depth=depth, **kw)
        solution = solve(graph, prices)
        tick = replay(graph, prices)
        assert solution.optimal
        assert max(span.end for span in tick) >= solution.makespan
        results.append((solution.makespan, max(span.end for span in tick)))
    assert results == [(84, 84), (76, 76)]


def test_comparison_reports_overlap_and_budget():
    from .life_pipeline import compare_life_candidates

    common = dict(tiles=2, pack=8, dma_in=4, rsp=20, dma_out=4,
                  scatter=6, prefetch_distance=1)
    candidates = [dict(common, name='single', buffer_depth=1),
                  dict(common, name='double', buffer_depth=2),
                  dict(common, name='triple', buffer_depth=3)]
    one, two, three = compare_life_candidates(candidates, staging_bytes_per_buffer=32,
                                                staging_budget_bytes=64)
    assert (one['tick_makespan_ticks'], two['tick_makespan_ticks']) == (84, 76)
    assert one['tick_cpu_rsp_overlap_ticks'] == 0
    assert two['tick_cpu_rsp_overlap_ticks'] > 0
    assert two['tick_busy_ticks']['rsp'] == 40
    assert two['tick_gap_to_bound_ticks'] == 0
    assert three['status'] == 'STAGING_BUDGET_EXCEEDED'


def test_v18_band_matches_source_pack_before_wait_and_geometry():
    import pytest
    from .life_pipeline import build_v18_band

    graph, prices = build_v18_band(pack=8, dma_in=4, rsp=20, dma_out=4, scatter=6)
    events = {event.id: event for event in graph.events}
    assert len(events) == 36
    for tile in range(5):
        assert f'pack:{tile + 1}' in events[f'scatter:{tile}'].prerequisites
    assert 'scatter:0' in events['pack:2'].prerequisites
    assert 'submit:0' in events['pack:1'].prerequisites
    assert 'dma_in:0' not in events['pack:1'].prerequisites
    assert solve(graph, prices).optimal
    with pytest.raises(ValueError, match='source ordering'):
        build_life_pipeline(tiles=2, pack=8, dma_in=4, rsp=20, dma_out=4,
                            scatter=6, buffer_depth=1, prefetch_distance=1,
                            source_order=True)
