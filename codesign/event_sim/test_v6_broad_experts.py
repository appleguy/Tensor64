"""Checks fixed-prior dispatch without access to project route files."""
from types import SimpleNamespace
from unittest.mock import patch
from codesign.event_sim import v6_broad_experts as broad
from codesign.event_sim import v6_packed_replay as p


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
