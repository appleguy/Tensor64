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
