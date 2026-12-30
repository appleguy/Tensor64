"""Host-only packed return and common scratch lease checks."""
from dataclasses import replace
from unittest import TestCase

from codesign.tick_e2e import token_cpsat, whole_token
from joint_imem_v8 import Binding
from joint_payload_v8 import geometry
from return_scratch_v6 import returns
import test_whole_token as fixture


class ReturnScratch(TestCase):
    nm = {"q4s_raw": (0x10000, 0x10600), "strip_raw": (0x20000, 0x209c0),
          "raw": (0x30000, 0x30100)}

    def output(self, page, width=768, rows=64, strip="stock"):
        abi = geometry(Binding((), None, strip_backing=strip))
        return returns(self.nm, page, width, dict(rows=rows, tiles=width//256*(rows//8)), abi)

    def test_strip_repeats_and_tail(self):
        for count in (104, 72):
            for backing in ("stock", "scheduled"):
                x = self.output("strip", rows=count, strip=backing)
                n = count//8
                self.assertEqual(x["maintained"], self.nm["strip_raw"])
                self.assertEqual(x["dma_bytes"], x["cpu_read_bytes"])
                self.assertEqual(x["dma_bytes"], 3*n*32)
                self.assertEqual(x["dma"][:n], x["dma"][2*n:])
                self.assertEqual(x["dma"][n], (0xf40, 0x204e0, 32))
                self.assertEqual(x["dma"][1], (0xf60, 0x20060, 32))
        with self.assertRaises(ValueError):
            self.output("strip", rows=64)

    def test_grouped_dma_and_scalar_reuse(self):
        for width, sizes in ((768, (128,) + (192,)*7 + (64,)),
                             (512, (64,) + (128,)*7 + (64,))):
            x = self.output("q4s", width)
            self.assertEqual(tuple(n for _, _, n in x["dma"]), sizes)
            self.assertEqual(x["maintained"], (0x10000, 0x10000 + sum(sizes)))
            self.assertEqual(len(x["cpu_reads"]), width//32)
            self.assertEqual(x["cpu_read_bytes"], sum(sizes))
        for page, width, n in (("q6",512,32), ("q4",768,64), ("q8",768,256)):
            x = self.output(page, width)
            self.assertEqual(x["maintained"], (0x30000, 0x30000 + max(64,n)))
            self.assertEqual(x["cpu_reads"], ((0x30000,n),)*(width//32))
            self.assertEqual(len(set(x["dma"])), 1)
            self.assertEqual(x["dma_bytes"], width//32*n)
        self.nm = {**self.nm, "raw":(0x30000,0x30020)}
        with self.assertRaises(ValueError):
            self.output("q6", 512)

    def test_common_join_and_layout(self):
        fixture.TestWholeToken.setUpClass()
        p = fixture.TestWholeToken.hit
        a, b = p.transfers[0].consumers
        events = tuple(replace(e,resources=(*e.resources,"rsp")) if e.id in (a,b) else e
                       for e in p.graph.events)
        p = replace(p,graph=replace(p.graph,events=events),
                    bindings={**p.bindings, a:{**p.bindings[a],"fixed_result":(0x40000,0x40100,b)}})
        payload = {"0/"+k:{"fixed_scratch": (0x30000,0x30040)} for k in (a,b)}
        x = whole_token.join([("a",p,None)],sp_dma=payload)
        self.assertEqual(x.verify(x.witness),p.result.makespan)
        ev = {e.id:e for e in x.model.graph.events}
        for key in payload:
            lease = key+".scratch@0"
            self.assertIn(lease,ev[key].reads)
            self.assertIn(lease,ev[key].writes)
        self.assertIn("0/"+a,ev["0/"+b].prerequisites)
        self.assertIn("0/"+a+".output@0",ev["0/"+b].reads)
        r, = (r for r in p.reservations if r.space=="rdram")
        original = token_cpsat.Layout((("rdram",*r.range),))
        def move(addr):
            return token_cpsat.Layout((("rdram",addr,addr+r.range[1]-r.range[0]),))
        token_cpsat._homes(x.reservations, original, (original,move(0x30040)))
        with self.assertRaisesRegex(ValueError,"physical layout"):
            token_cpsat._homes(x.reservations, original, (original,move(0x30020)))
        with self.assertRaises(ValueError):
            whole_token.join([("a",p,None)],sp_dma={"0/"+a:{"fixed_scratch":r.range}})


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
