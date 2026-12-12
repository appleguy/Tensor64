"""Regression and safety checks for the two-bank guarded event reconstruction."""
from dataclasses import replace
import pytest

from . import l1_chain as C
from .resource_dag import schedule_tasks


GEOMETRIES = [(56, False, 18, 10440, 82976), (96, False, 12, 6960, 4216),
              (96, True, 13, 8120, 3056)]


def validate(schedule, graph):
    spans = {a.name:a for a in schedule.spans}
    assert len(spans) == len(graph.tasks) == len(schedule.spans)
    for task in graph.tasks:
        a = spans[task.name]
        assert all(spans[x].end <= a.start for x in task.depends_on)
    for resource, capacity in C.T.RESOURCES.items():
        assert capacity == 1
        ordered = sorted((a.start,a.end) for a in spans.values()
                         if resource in a.resources and a.start < a.end)
        assert all(b <= c for (_,b),(c,_) in zip(ordered,ordered[1:]))
    owners = {}
    total = 0
    for a in sorted(spans.values(),key=lambda x:x.start):
        item = graph.labels[a.name]
        if item["stage"] != "weights":
            continue
        total += item["bytes"]
        bank = item["bank"]
        lo,hi = graph.mem["spans"][bank]
        assert lo == item["addr"] and lo+item["bytes"] <= hi
        release = owners.get(bank)
        assert item["release"] == release
        issue = spans[a.name[:-3]+".pi_issue"]
        assert issue.end <= a.start
        for src in [item["route"],release]:
            if src is not None:
                assert src in issue.dependencies and spans[src].end <= issue.start
        owners[bank] = a.name[:-3]+".done"
    assert total == graph.counts["weight_pi"]
    return spans


@pytest.mark.parametrize("width,split,n,table,margin",GEOMETRIES)
@pytest.mark.parametrize("math",["exact","fold16"])
def test_two_bank_pair(width, split, n, table, margin, math):
    schedule,g = C.pair(C.defaults(width),split=split,arithmetic=math)
    spans = validate(schedule,g)
    assert schedule == schedule_tasks(g.tasks,C.T.RESOURCES)
    assert g.counts["requests"] == g.counts["pair_commands"] == n
    assert g.counts["weight_pi"] == 792576 and g.counts["projection_mac"] == 1572864
    assert g.counts["pair_sp_bytes"] == 792576+96*128+n*1600
    assert g.counts["pair_dmas"] == 96*9+n*2
    assert g.counts["guard_cold_bytes"] == table and g.mem["rdram_margin"] == margin
    assert g.mem["after_program"] == 450544-table
    assert g.mem["cold_payload"] == 5250064+table
    assert g.mem["model_rom"] == 64561168+table
    assert g.mem["spans"]["expert_guard"][1] == g.mem["rdram_high"]
    assert all(b <= c for (_,b),(c,_) in zip(sorted(g.mem["spans"].values()),
                                            sorted(g.mem["spans"].values())[1:]))
    assert spans["p0.A.e0.gate.0.pi_issue"].end <= spans["p0.A.e0.gate.0.pack"].start
    prefixes = [g.labels[a.name]["guard_stop"] for a in schedule.spans if a.name.endswith(".done")]
    assert prefixes.count(16) == 6 and len(prefixes) == n
    assert sum(a.end-a.start for a in schedule.spans if a.name.endswith(".active")) == (
        96*g.cell['stripe']+n*g.cell['launch'])
    assert schedule.makespan_ticks == {
        (56,False):(1664415,1650873),(96,False):(1661241,1657233),
        (96,True):(1656308,1645294)
    }[width,split][math=="fold16"]


@pytest.mark.parametrize("width,split,n,table,margin",GEOMETRIES)
@pytest.mark.parametrize("stress", [False, True])
def test_swapped_refinement_is_causal_and_byte_identical(width,split,n,table,margin,stress):
    cfg = C.defaults(width,contention=stress)
    a,_,_ = C.simulate(cfg,split=split)
    b,s,g = C.simulate(cfg,split=split,refinements="under_up")
    spans = validate(s,g)
    assert a["traffic"] == b["traffic"] and a["allocation"] == b["allocation"]
    assert b["ticks"] < a["ticks"]
    assert g.counts["expert_pairs"]==15 and g.counts["pair_commands"]==15*n
    assert g.counts["weight_pi"]==13737984 and g.counts["projection_mac"]==52494336
    assert g.counts["kv_write_range"]==41472
    for op in g.program.core:
        t = op.tag+"."
        first = spans[t+"e0.gate.0.pi"]
        second = spans[t+"e0.up.0.pi"]
        assert first.start >= spans[t+"route"].end
        assert first.start <= spans[t+"micro0.gate.0.submit"].start
        assert spans[t+"micro0.renorm"].end <= spans[t+"e0.gate.0.pack"].start
        last_gate = spans[t+("e0.gate.2.done" if width==56 else "e0.gate.1.done")]
        assert max(last_gate.end,second.start) <= spans[t+"micro1.gate.0.submit"].start
        assert spans[t+"micro1.renorm"].end <= spans[t+"e0.up.0.pack"].start
        if width==96:
            assert spans[t+"e0.up.0.pack"].end <= second.end
        assert spans[t+"mix"].end <= spans[t+"res2"].start


def test_reject_unbound_costs():
    for field in (dict(panel_tiles=72),dict(dispatch_ticks=299),dict(integrity=True),
                  dict(sp_mb=295),dict(pi_factor=.95),dict(positions=127)):
        with pytest.raises(ValueError):
            C.pair(replace(C.defaults(),**field))
    with pytest.raises(ValueError):
        C.pair(C.defaults(56),split=True)
    with pytest.raises(ValueError):
        C.simulate(refinements="parallel")
