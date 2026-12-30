"""Exercise the same fixed leases, score slicing and selector ABI as the V6 adapter."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase

from codesign.tick_e2e import whole_token
from codesign.tick_e2e.event_ir import Event
from joint_imem_v8 import Binding
from joint_payload_v8 import geometry
from linked_pages_v8 import dmem
from selector_scan_v6 import bind_selector_scans
from whole_token_v6 import _score_slices


class SelectorScan(TestCase):
    abi = geometry(Binding((), None))
    span = (0x80020000, 0x80020d00)

    def fixture(self, rows):
        requests, bindings, events, payload = [], {}, [], {}
        first = 0
        for i, count in enumerate(rows):
            use, key = str(i), f"0/{i}"
            requests.append(NS(consumers=(use,), band=NS(role="head", row=first)))
            close = (i+1) % 8 == 0 or i+1 == len(rows)
            bindings[use] = dict(rows=count, first=first, ordered_reduce=close)
            visits = [dict(op="project", page="strip")]
            if close:
                visits.append(dict(op="scan", page="head", dmem=dmem("head", 832)))
            payload[key] = dict(visits=tuple(visits))
            events.append(Event(key, "use", (), ("rsp",), "head"))
            first += count
        wave = NS(requests=requests, model=NS(bindings=bindings))
        slices, final = _score_slices(wave, self.span)
        if final:
            events.append(Event("tail", final, (), (), "head"))
        outputs = [("0/"+use, req.band, result, None if result[2] == final else "0/"+result[2], False)
                   for req, (use, result) in zip(requests, slices.items(), strict=True)]
        fixed, _, events = whole_token._output_leases(outputs, {final:["tail"]}, events)
        streams = (("head", NS(transfers=requests), None),)
        return whole_token.Joined(NS(graph=NS(events=events)), {}, fixed, {}, (), streams, {}, payload)

    def test_full_and_partial(self):
        x = self.fixture([104]*307+[72])
        bound = bind_selector_scans(x, self.span, self.abi)
        sources = [v["score_source"] for p in bound.sp_dma.values() for v in p["visits"]
                   if v["op"] == "scan"]
        self.assertEqual([s["first"] for s in sources], list(range(0,32000,832)))
        self.assertEqual([s["dma"] for s in sources],
                         [(self.span[0],0,3328)]*38 + [(self.span[0],0,1536)])
        self.assertEqual(sources[0]["reader"], "0/7")
        self.assertEqual(sources[-1]["reader"], "tail")
        self.assertEqual(sources[-1]["writeback"], (self.span[0],self.span[0]+1536))
        self.assertEqual([s[1:] for s in sources[-1]["slices"]],
                         [(0,416),(416,416),(832,416),(1248,288)])
        self.assertEqual(len({s[0] for q in sources for s in q["slices"]}), 308)
        self.assertIs(bound.reservations, x.reservations)
        self.assertNotIn("score_source", x.sp_dma["0/7"]["visits"][-1])
        full = bind_selector_scans(self.fixture([104]*8), self.span, self.abi)
        self.assertEqual(full.sp_dma["0/7"]["visits"][-1]["score_source"]["reader"], "0/7")

    def test_wrong_reader_or_scan(self):
        for fault in ("read", "length", "offset", "early", "missing", "alias"):
            x = self.fixture([104,72])
            events = x.model.graph.events
            if fault == "read":
                events[-1] = replace(events[-1], reads=events[-1].reads[1:])
            elif fault == "length":
                x.reservations[0] = replace(x.reservations[0], size=400)
            elif fault == "offset":
                x.sp_dma["0/1"]["visits"][-1]["dmem"]["scores"] = (8,3336)
            elif fault == "early":
                x.sp_dma["0/0"] = x.sp_dma["0/1"]
            elif fault == "alias":
                x.reservations.append(NS(space="rdram", range=(self.span[1]-8,self.span[1]),
                                         band=NS(role="head")))
            else:
                x.sp_dma["0/1"]["visits"] = x.sp_dma["0/1"]["visits"][:-1]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                bind_selector_scans(x, self.span, self.abi)


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
