"""Checks fixed-prior dispatch without access to project route files."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import pytest

from codesign.event_sim import v6_broad_experts as broad
from codesign.event_sim import v6_packed_replay as p
from codesign.event_sim.test_v6_event_cost import synthetic_clock
from codesign.event_sim.test_v6_search_adapter import model
from codesign.event_sim.v6_pi_lookahead import ActivationCarry, ExpertPrep, Gate48Probe, SplitProbe


class Fixed:
    def __init__(self):
        self.programs=SimpleNamespace(order=[(layer,2*key) for layer in range(12) for key in range(24)])
    def causal(self, seq):
        for _ in seq[1:]:
            yield [tuple((key,page) for page in range(4) for key in range(24)) for _ in range(12)]


def test_supplied_predictor_does_not_fit_on_scored_prompts():
    step=SimpleNamespace(layers=tuple((0,1,2,3) for _ in range(12)))
    prompts=[[step,step],[step,step]]
    with patch.object(p.leases,'fit',side_effect=AssertionError('scored data fitted')):
        tape=p.selection(prompts,{},62,predictor=Fixed())
    assert tape['pins_by_fold'][0]==tape['pins_by_fold'][1]
    assert tape['rows'][0][2]==tape['rows'][1][2]
    assert all(len(layer[3])==8 for row in tape['rows'] for layer in row[2])
    assert all(all(a[4]==layer[2]+8 for a in arrivals)
               for row,position in zip(tape['rows'],tape['early_landing'],strict=True)
               for layer,arrivals in zip(row[2],position,strict=True))


def test_native_ownership_preserves_sources_and_observation():
    step = SimpleNamespace(layers=tuple((0, 1, 2, 3) for _ in range(12)))
    tape = p.selection([[step, step]], {}, 213, predictor=Fixed())
    positions = [(0, 1, [(list(keys), None, None) for keys in step.layers])]
    arm = broad.NATIVE_ARMS["stable213"]
    sources = broad.native_sources((288, 420)*6)
    refs, _ = p.ownership(arm, tape, positions, sources, native=True)
    for layer, ((owners, jobs), (keys, depths, _, slate)) in enumerate(zip(refs[0][0], tape["rows"][0][2])):
        assert list(map(len, owners)) == depths
        for (key, page), (file_sector, sectors, _) in zip(slate, jobs, strict=True):
            edges = broad.pack.warm(111)
            assert file_sector == sources[layer]["bases_by_key"][key]+edges[page]
            assert sectors == edges[page+1]-edges[page]
        for ix, _, _, required, full, _ in tape["early_landing"][0][layer]:
            assert jobs[ix][2] in arm.slots()[69:]
            assert required <= full


def test_native_clocks_use_physical_band_order_and_exact_piece():
    names = ("gate4", "up4", "dn4", "dn6")
    clocks = {key: {bank: dict(idle=20+i, work_delta=i+1, bytes=100)
                    for i, bank in enumerate(("s", "d"))} for key in names}
    base = SimpleNamespace(carry=lambda band, size: (1, 2, 3, 4))
    dual = broad.bank_prices(clocks, "dual-q4")(base, 420)
    assert broad.shapes(420) == ("gate4",)*8 + ("up4",)*8 + ("dn6",)*12
    assert dual.carry(0, 100) == (1, 2, 23, 4)
    assert dual.carry(8, 99) == (1, 2, 21, 4)
    assert dual.carry(16, 100) == (1, 2, 21, 4)
    assert (dual.matched_carries, dual.unmatched_carries, dual.paired_work_delta) == (2, 1, 3)


def test_signed_clocks_only_replace_q6_and_require_an_exact_fragment():
    old = dict(idle=30,work_delta=5,bytes=26880)
    clocks = {k: {"s":old} for k in ("gate4","up4","dn4","dn6")}
    signed = {"dn6":{"s":dict(old,idle=31,work_delta=3),
                     "d":dict(old,idle=25,work_delta=-2)}}
    base = SimpleNamespace(carry=lambda band,size: (1,2,0,4))
    for variant, bank in (("signed-s","s"),("signed-d","d")):
        price = broad.bank_prices(clocks,variant,signed=signed)
        assert price(base,288).consume == (30,)*112
        clock = price(base,420)
        assert clock.carry(15,26880) == (1,2,35,4)
        expected = signed["dn6"][bank]
        assert clock.carry(16,26880) == (1,2,expected["idle"]+expected["work_delta"],4)
        assert clock.carry(16,26872) == (1,2,expected["idle"],4)


def prep_replay(down, prep, *, detail=True, dat_scale=1, row_probe=None, high_wire=None):
    service = model().services["resident1"]
    service = replace(service, dat=tuple(round(t*dat_scale) for t in service.dat))
    state = dict(donors=(None,), range_ledger=None, masks=None)
    _, slots = broad.pack.slots("stable213")
    owners = ((slots[0],), (slots[77],), (), (slots[3],))
    clock = synthetic_clock()
    if high_wire is not None:
        clock.wire[14336] = high_wire
    clock.gaps["gate", "read_consume"] = 37
    panel = {kind: {"s": dict(idle=61_100, work_delta=0, bytes=28_416)}
             for kind in ("gate4", "up4", "dn4", "dn6")}
    with (patch.object(p, "STATE", state, create=True),
          patch.object(p.trial.idle, "prices", return_value=(service,)),
          patch.object(p.trial, "fit", return_value=clock)):
        engine = p.engine("resident1", 0, 111, "long", "native", -1, native=True,
                          prep=prep, detail=detail, release="d-complete", row_probe=row_probe,
                          consumer=broad.bank_prices(panel, "single"))
        result = engine(down, tuple(map(len, owners)), -1, 0, (0,)*4, owners, 0, 0)
    if not detail:
        return result
    keys = (4, 5, 6, 7)
    return result, broad.native_trace(result[:3], result[3], down, broad.native_sources((down,)*12)[0],
                                      keys, tuple(map(len, owners)), 61, (), owners,
                                      release="d-complete")


@pytest.mark.parametrize("down", [288, 420])
def test_prep_runs_between_real_dependencies(down):
    def plan(kind):
        return ExpertPrep(normalized=3_000_000, q4_setup=19, down_activation=23,
                          q6_setup=29 if kind == 420 else 0)

    control, before = prep_replay(down, None)
    result, trace = prep_replay(down, plan)
    assert result[:3] == prep_replay(down, plan(down), detail=False)
    explicit_zero, _ = prep_replay(down, ExpertPrep())
    assert explicit_zero[:3] == control[:3]
    assert trace["keys"] == before["keys"] == (4, 5, 6, 7)
    assert trace["demand_jobs"][0] == before["demand_jobs"][0]
    assert trace["head_reads"][0]["head"] > before["head_reads"][0]["head"]
    assert sorted((piece["cart"], piece["size"]) for piece in trace["pi"] if piece["band"] == 28) == [
        (trace["prefix_owners"][1][0], 4096), (trace["prefix_owners"][1][0]+4096, 24320)]
    assert trace["prep"][0]["start"] == trace["publications"][0]["published"]
    assert [span["rank"] for span in trace["prep"] if span["kind"] == "q4_setup"] == (
        list(range(4)) if down == 420 else [0])
    for rank in range(4):
        gate = next(e for e in trace["events"] if e["kind"] == "gate" and e["args"] == (rank,))
        act = next(e for e in trace["prep"] if e["kind"] == "down_activation" and e["rank"] == rank)
        assert act["start"] == gate["end"]
        if down == 420:
            code = next(e for e in trace["prep"] if e["kind"] == "q6_setup" and e["rank"] == rank)
            assert code["start"] == act["end"]
        kind = "dn6" if down == 420 else "dn4"
        consume = next(e for e in trace["events"] if e["kind"] == "consume" and (
            e["band"] if "band" in e else e["args"][0]) == 28*rank+16)
        shape = consume["shape"] if "shape" in consume else consume["args"][1]
        assert shape == kind
        assert consume["start"] >= (code if down == 420 else act)["end"]
    for span in trace["prep"]:
        assert span["start"] < span["end"]
        for event in trace["events"]:
            assert event["end"] <= span["start"] or event["start"] >= span["end"]
    assert trace["timing"]["total"] == sum(trace["timing"]["shares"].values()) == result[0]
    assert sum(value for key, value in trace["timing"]["shares"].items() if key.startswith("prep_")) == (
        3_000_000 + 4*23 + (4*19 + 4*29 if down == 420 else 19))
    assert sum(result[1][:len(p.TERMS)]) == result[0]
    assert trace["terminal_window"] == before["terminal_window"] > 0
    joins = trace["pi"]
    assert all(a["joined"] <= b["issue"] for a, b in zip(joins, joins[1:]))
    assert all(piece["head"] >= piece["required_head"] for piece in joins)
    for post in trace["publications"]:
        assert post["head"] >= trace["first_demand"] + post["release"]["head"]
        for rank, minimum in post["release"]["fence"]:
            assert any(t["rank"] == rank and t["ack"] >= minimum and t["joined"] <= post["issue"]
                       for t in joins)
    for rank in range(4):
        assert [piece for piece in joins if piece["rank"] == rank][-1]["ack"] == broad.pack.offsets(down)[-1]
    assert [(p["tail_before"], p["tail_after"], p["release"]) for p in trace["publications"]] == [
        (p["tail_before"], p["tail_after"], p["release"]) for p in before["publications"]]


@pytest.mark.parametrize("down", [288, 420])
def test_export_keeps_required_head_even_without_a_wait_poll(down):
    from . import v6_attribution, v6_resource_trace
    _, layer = prep_replay(down, ExpertPrep(q4_setup=7))
    layer.update(layer=0,controller_count=0)
    row = dict(layer,expert_count=layer["count"],cursor=layer["first_early"],
               embedded_prep=sum(p["end"]-p["start"] for p in layer["prep"]),
               components=layer["timing"]["shares"])
    spans, waits = [], []
    v6_resource_trace.detail(layer,row,0,spans,waits)
    sync = [w["pi_piece"] for w in waits if "pi_piece" in w]
    source = [p for p in layer["pi"] if p["wire"] is None]
    assert sync and [w["required_head"] for w in sync] == [p["required_head"] for p in source]
    assert [w["cart"] for w in sync] == [p["cart"] for p in source]
    trace = dict(hz=46875000,ticks=layer["count"],spans=spans,waits=waits,
                 layers=[dict(layer=0,start=0,expert=0,expert_end=layer["count"],end=layer["count"])])
    by_gate = v6_attribution.annotate(trace)["attribution"]["synchronous_pi"]["by_gate"]
    assert sum(v["pieces"] for v in by_gate.values()) == len(sync)


def test_free_q6_upload_still_requires_q4_reload():
    _, trace = prep_replay(420, ExpertPrep(q4_setup=7))
    assert [(span["kind"], span["rank"]) for span in trace["prep"]] == [
        ("q4_setup", rank) for rank in range(4)]


@pytest.mark.parametrize(("down", "scale", "size"), [(288, 1.15, 18944), (420, 1.10, 26880)])
def test_activation_carry_joins_before_setup_and_does_not_double_charge(down, scale, size):
    quiet = ExpertPrep(down_activation=20_000, q6_setup=100 if down == 420 else 0)
    candidate = replace(quiet, activation_carry=ActivationCarry(21_000, 74, 110, 50))
    (elapsed, terms, terminal, _), trace = prep_replay(down, candidate, dat_scale=scale)
    assert prep_replay(down, candidate, detail=False, dat_scale=scale) == (elapsed, terms, terminal)
    assert terms[-4:] == (1, 1000, 0, 0)
    [pi] = [piece for piece in trace["pi"] if piece["overlap"] == "activation"]
    _, control = prep_replay(down, quiet, dat_scale=scale)
    base_pi = next(piece for piece in control["pi"] if (piece["band"], piece["part"]) == (16, 0))
    assert (pi["band"], pi["size"], pi["cart"], pi["dest"], pi["ack"]) == (
        16, size, base_pi["cart"], base_pi["dest"], base_pi["ack"])
    gate = next(e for e in trace["events"] if e["kind"] == "gate")
    [prep] = [e for e in trace["prep"] if e["rank"] == 0 and e["kind"] == "down_activation"]
    assert pi["issue"] >= gate["end"] and pi["head"] >= pi["required_head"]
    assert pi["wire"] == [pi["issue"]+74, pi["finish"]]
    assert pi["activation"] == [prep["start"], prep["end"]]
    assert pi["issue_span"] == [pi["issue"], prep["start"]]
    assert prep["end"]-prep["start"] == 21_000
    assert pi["join_span"] == [max(pi["finish"], prep["end"]), pi["joined"]]
    assert pi["joined"]-pi["join_span"][0] == 50
    assert all(r["end"] <= pi["issue"] or r["start"] >= pi["joined"] for r in trace["head_reads"])
    assert all(p["published"] <= pi["issue"] or p["issue"] >= pi["joined"] for p in trace["publications"])
    if down == 420:
        setup = next(e for e in trace["prep"] if e["rank"] == 0 and e["kind"] == "q6_setup")
        assert setup["start"] == pi["joined"]
    assert all(e["end"] <= prep["start"] or e["start"] >= prep["end"] for e in trace["events"])
    assert sum(trace["timing"]["shares"].values()) == trace["timing"]["total"] == elapsed
    assert trace["timing"]["shares"]["prep_down_activation"] == 81_000
    assert sum(terms[:len(p.TERMS)]) == elapsed


def test_first_down_requires_the_measured_payload_and_observed_head():
    from codesign.event_sim.v6_resource_trace import detail, validate
    for down,scale,width in ((288,1.59,18944),(420,1.35,26880)):
        port=ActivationCarry(21_000,74,110,50,gate_check=True,measured_bytes=width)
        plan=ExpertPrep(down_activation=20_000,q6_setup=100 if down==420 else 0,
                          activation_carry=port)
        (elapsed,terms,last,_),trace=prep_replay(down,plan,dat_scale=scale)
        assert terms[-2:]==(3,2)
        wrong=replace(plan,activation_carry=replace(port,measured_bytes=width-16))
        rejected,_=prep_replay(down,wrong,dat_scale=scale)
        assert rejected[1][-4:]==(0,0,0,0)
        row=dict(layer=0,keys=trace["keys"],early_jobs=trace["early_jobs"],cursor=trace["first_early"],
                 terminal_window=last,expert_count=elapsed,controller_count=0,
                 embedded_prep=sum(t["end"]-t["start"] for t in trace["prep"]),
                 components=dict(zip(p.TERMS,terms)))
        spans,waits=[],[]
        detail(dict(trace,layer=0,controller_count=0),row,0,spans,waits)
        validate(dict(ticks=elapsed,spans=spans,waits=waits))
        assert sum("before down activation" in t[3] for t in spans)==3


def test_activation_carry_already_joined_is_an_exact_noop():
    quiet = ExpertPrep(down_activation=20_000)
    trial = replace(quiet, activation_carry=ActivationCarry(30_000, 74, 110, 50, gate_check=True))
    a, before = prep_replay(288, quiet)
    b, after = prep_replay(288, trial)
    assert b[:3] == (a[0], a[1]+(0, 0, 0, 0), a[2])
    assert before == after
    assert all(p["overlap"] == "first" for p in after["pi"] if p["band"] % 28 == 16)


@pytest.mark.parametrize(("down", "scale"), [(288, 1.59), (420, 1.35)])
def test_gate_check_does_one_fitted_read_and_obeys_the_sample(down, scale):
    carry = ActivationCarry(21_000, 74, 110, 50)
    fallback = ExpertPrep(down_activation=20_000, q6_setup=100 if down == 420 else 0,
                          activation_carry=carry)
    trial = replace(fallback, activation_carry=replace(carry, gate_check=True))
    a, before = prep_replay(down, fallback, dat_scale=scale)
    b, trace = prep_replay(down, trial, dat_scale=scale)
    assert before["demand_jobs"][0] == trace["demand_jobs"][0]
    assert a[1][-2:] == (0, 0)
    assert b[1][-2:] == (3, 2)
    gates = [e for e in trace["events"] if e["kind"] == "gate"]
    checks = [e for e in trace["events"] if e["kind"] == "read_gate"]
    assert len(checks) == b[1][-2]
    first = {e["rank"]: e for e in trace["prep"] if e["kind"] == "down_activation"}
    for sample in checks:
        start, end = sample["start"], sample["end"]
        gate = next(e for e in gates if e["end"] == start-37)
        rank = gate["args"][0]
        assert end-start == 192 and sample["clock"] == "read_consume"
        [read] = [r for r in trace["head_reads"] if (r["start"],r["end"]) == (start,end)]
        need = sample["required_head"]
        prior = [r for r in trace["head_reads"] if r["end"] <= start]
        assert prior[-1]["head"] < need
        assert any(p["published"] <= start and p["tail_after"] >= need for p in trace["publications"])
        issued = [p for p in trace["pi"] if p["rank"] == rank and p["overlap"] == "activation"]
        if read["head"] >= need:
            [piece] = issued
            assert piece["head"] == read["head"] and piece["issue"] >= end
        else:
            assert not issued
            assert first[rank]["start"] == end
    assert sum(trace["timing"]["shares"].values()) == trace["timing"]["total"] == b[0]
    assert prep_replay(down, trial, detail=False, dat_scale=scale) == b[:3]


@pytest.mark.parametrize(("wire", "hit"), [(13_125, True), (40_000, False)])
def test_row32_probe_keeps_ack_hole_and_consumer_budget(wire, hit):
    prep = ExpertPrep(down_activation=20_000, q6_setup=100)
    plan = SplitProbe(120, 35, 70, 55, first_work=31_200)
    a, before = prep_replay(420, prep, high_wire=wire)
    b, after = prep_replay(420, prep, high_wire=wire, row_probe=plan)
    assert b[1][-2:] == (1, int(hit))
    assert sum(b[1][:len(p.TERMS)]) == b[0]
    assert sum(after["timing"]["shares"].values()) == b[0]
    assert prep_replay(420, prep, detail=False, high_wire=wire, row_probe=plan) == b[:3]
    high, low = [t for t in after["pi"] if t["band"] == 107]
    baseline = [t for t in before["pi"] if t["band"] == 107]
    assert [tuple(t[k] for k in ("head","required_head","ack","slot","dest","cart","size"))
            for t in (high,low)] == [
           tuple(t[k] for k in ("head","required_head","ack","slot","dest","cart","size")) for t in baseline]
    assert high["ack"] == 642816 and low["ack"] == 669696
    assert high["probe_idle"] is hit
    from .v6_resource_trace import detail,validate
    row=dict(layer=11,keys=after["keys"],early_jobs=after["early_jobs"],cursor=after["first_early"],
             terminal_window=b[2],expert_count=b[0],controller_count=0,
             embedded_prep=sum(t["end"]-t["start"] for t in after["prep"]),
             components=dict(zip(p.TERMS,b[1])))
    spans,waits=[],[]
    detail(dict(after,layer=11,controller_count=0),row,0,spans,waits)
    validate(dict(ticks=b[0],spans=spans,waits=waits))
    assert sum("row 32 · PI "+("clear" if hit else "busy") in s[-1] for s in spans)==1
    assert sum("low fragment after row 32" in s[-1] and "pi" in s[2] for s in spans)==int(hit)
    assert high["probe"][0] == baseline[0]["issue"]+109+31_200
    assert high["probe"][1]-high["probe"][0] == plan.probe
    consumes = [e for e in after["events"] if e["kind"] == "consume" and e.get("args", ())[0:1] == (106,)]
    consumes += [e for e in after["events"] if e.get("band") == 106]
    assert sum(e["end"]-e["start"] for e in consumes) == 61_100
    if hit:
        assert low["overlap"] == "row_low" and low["issue"] == high["joined"]
        assert low["join_span"][1] == low["joined"]
        assert not any(high["issue"] < p["start"] < low["joined"] for p in after["head_reads"])
        assert not any(high["issue"] < p["published"] < low["joined"] for p in after["publications"])
    else:
        assert low["overlap"] == "sync"
        assert b[0]-a[0] == plan.probe


def test_row32_probe_is_disabled_for_q4_or_unmatched_band():
    for down, band in ((288, None), (420, 105)):
        base, old = prep_replay(down, None)
        check, new = prep_replay(down, None, row_probe=SplitProbe(120, 35, 70, 55, band))
        assert check[:3] == (base[0], base[1]+(0, 0), base[2])
        assert old == new


@pytest.mark.parametrize("prefix_wire,hit", [(10_000, True), (50_000, False)])
def test_gate48_preserves_ack_and_pays_segmentation_on_busy(prefix_wire, hit):
    probe = Gate48Probe(120, 35, 70, 55, segment=225)
    row32 = SplitProbe(120, 35, 70, 55)
    backing = p.simulate
    transfers = p.px.v6c_transfers

    def replay(gate48, detail=True, row_probe=row32, *, first_size=17408):
        def bind(*args, **kwargs):
            placement, packed = transfers(*args, **kwargs)
            rows = list(packed.rows)
            need, pieces = rows[90]
            origin = pieces[0][3]
            page = 0x37e0000
            rows[90] = need, (
                (page-first_size, first_size, 0, origin),
                (page, 28416-first_size, first_size, origin+first_size),
            )
            return placement, replace(packed, rows=tuple(rows))

        def simulate(*args, **kwargs):
            kwargs["timing"].wire[17408] = prefix_wire
            return backing(*args, **kwargs, gate48_probe=gate48)

        with (patch.object(p.px, "v6c_transfers", side_effect=bind),
              patch.object(p, "simulate", side_effect=simulate)):
            return prep_replay(420, ExpertPrep(down_activation=20_000, q6_setup=100),
                               detail=detail, dat_scale=.01, row_probe=row_probe)

    a, before = replay(None)
    b, after = replay(probe)
    raw = b[3]
    stats = raw["stats"]
    [check] = raw["gate48"]
    assert (stats["gate48_checks"], stats["gate48_hits"], stats["gate48_segment_cost"]) == (1, int(hit), 225)
    assert stats["row_checks"] == a[3]["stats"]["row_checks"] == 1
    assert sum(b[1][:len(p.TERMS)]) == b[0] == sum(after["timing"]["shares"].values())
    assert replay(probe, detail=False) == b[:3]
    assert (check["consumer"], check["band"], check["slot"], check["idle"]) == (89, 90, 0, hit)
    assert check["probe"][1]-check["probe"][0] == 120
    assert check["segment"][1]-check["segment"][0] == 225
    prefix, suffix = [piece for piece in after["pi"] if piece["band"] == 90]
    identity = ("band","part","cart","size","dest","slot","ack","required_head")
    assert [tuple(piece[k] for k in identity) for piece in after["pi"]] == [
        tuple(piece[k] for k in identity) for piece in before["pi"]]
    assert (prefix["ack"], suffix["ack"]) == (187904, 198912)
    assert all(piece["head"] >= piece["required_head"] for piece in after["pi"])
    assert suffix["issue"] >= prefix["joined"]
    [work] = [event for event in before["events"] if event.get("band") == 89]
    assert check["probe"][0] == work["start"]+61_100*3//4
    if hit:
        assert suffix["overlap"] == "row_suffix" and suffix["issue"] == prefix["joined"]
        assert not any(prefix["issue"] < read["start"] < suffix["joined"] for read in after["head_reads"])
        assert not any(prefix["issue"] < post["issue"] < suffix["joined"] for post in after["publications"])
    else:
        assert suffix["overlap"] == "sync"
        assert b[0]-a[0] == 345
    c, old = replay(None, first_size=17392)
    d, unmatched = replay(probe, first_size=17392)
    assert d[:3] == c[:3]
    assert unmatched == old and d[3]["gate48"] == []
