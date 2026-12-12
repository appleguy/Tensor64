from dataclasses import replace
import pytest

from . import l1_gqa as G


def test_kv_producer_and_read_dependencies():
    c = G.R.C.defaults()
    previous = G.R.simulate(c, split=True)[0]
    rep, plan, graph = G.simulate(c)
    traffic = rep["traffic"]
    assert traffic["kv_appends"] == 18
    assert traffic["kv_pairs"] == 84
    assert traffic["attention_sp_bytes"] == 84*(9504+9248)
    assert traffic["attention_dmas"] == 84*(19+11)
    assert traffic["kv_write_payload"] == 18*4*132
    assert traffic["kv_write_range"] == 18*4*592
    assert traffic["weight_pi"] == previous["traffic"]["weight_pi"]
    assert rep["allocation"] == previous["allocation"]
    assert rep["attention"]["sha256"] == G.DIGEST
    spans = {s.name: s for s in plan.spans}
    appends = {meta["slot"]: spans[name].end for name, meta in graph.labels.items()
               if meta["stage"] == "kv_append"}
    assert sorted(appends) == list(range(18))
    calls = [s for s in plan.spans if graph.labels[s.name]["stage"] == "attention"]
    assert len(calls) == 168
    for hit in calls:
        meta = graph.labels[hit.name]
        assert meta["queries"] == 2 and meta["kv_head"] in range(4)
        assert appends[meta["slot"]] <= hit.start
        transfer = spans[hit.name[:-3]+"stream"]
        assert transfer.start == hit.start and transfer.end <= hit.end
    assert len([t for t in graph.tasks if graph.labels[t.name]["stage"] == "submit" and
                (".kdot" in t.name or ".vdot" in t.name)]) == 0


def test_calibrated_regime_and_resource_sensitivity():
    c = G.R.C.defaults()
    for r, w in [("blocked", "cde"), ("strided", "uncached"), ("other", "cached")]:
        with pytest.raises(ValueError):
            G.simulate(c, read=r, write=w)
    for overrides in [dict(cpu_factor=2), dict(positions=127), dict(smooth=False), dict(paired=False)]:
        with pytest.raises(ValueError):
            G.simulate(replace(c, **overrides))
    price = lambda **kw: G.simulate(c, **kw)[0]["ticks"]
    best = price()
    assert best < price(write="cached")
    assert best < price(read="strided", write="cde")
    assert best < price(read="reference")
    assert best < G.simulate(replace(c, contention=True))[0]["ticks"]
