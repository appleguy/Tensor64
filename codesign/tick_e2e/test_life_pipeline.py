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
