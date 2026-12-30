"""Host-only packed return and common scratch lease checks."""
from dataclasses import replace
from types import SimpleNamespace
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

    def test_q6_down_keeps_two_banks_through_last_fold(self):
        abi = geometry(Binding((), None, strip_backing="scheduled"))
        shape = dict(rows=64, tiles=16, valid=26880)
        returns_ = returns(self.nm, "strip", 512, shape, abi, q6_down=True)
        self.assertEqual(returns_["cache_spans"], ((0x20000, 0x20300), (0x204e0, 0x207e0)))
        self.assertEqual(returns_["maintained"], (0x20000, 0x207e0))
        self.assertEqual(returns_["dma"][8], (0xf40, 0x204e0, 32))
        self.assertEqual(returns_["dma"][-1], (0xf60, 0x20780, 32))
        self.assertEqual(returns_["dma_bytes"], 512)
        self.assertEqual([fold["ready"] for fold in returns_["folds"]],
                         ["slab0_join", "slab1_sig1", "slab1_join"])
        self.assertEqual([fold["tiles"] for fold in returns_["folds"]], [(0, 8), (0, 4), (4, 8)])
        with self.assertRaisesRegex(ValueError, "Q6D return geometry"):
            returns(self.nm, "strip", 512, dict(shape, valid=27136), abi, q6_down=True)

    def test_q6_down_payload_keeps_packet_input_and_both_raw_banks(self):
        from whole_token_v6 import _payload

        abi = geometry(Binding((), None, strip_backing="scheduled"))
        packet = 0x50000
        band = SimpleNamespace(role="down", layer=0, expert=3, valid_bytes=26880, pi_bytes=27136)
        tx = SimpleNamespace(band=band, ram="down")
        landing = SimpleNamespace(id=tx.ram, space="rdram", address=packet, size=band.pi_bytes,
                                  range=(packet, packet + band.pi_bytes), band=band)
        plan = SimpleNamespace(reservations=(landing,))
        data = SimpleNamespace(
            doc={"expert_layers": [{"group": "HALF"}]},
            shapes={"down": dict(rows=64, cols=512, tiles=16, valid=26880, backing=27136, stride=1680,
                                cpu_reads=[(i * 1680 + 1664, (i + 1) * 1680) for i in range(16)])},
            nm=dict(self.nm, projection_input=(0x60000, 0x60000 + abi["INPUT_VECTOR_BYTES"]),
                    q6_constants=(0x70000, 0x70020)),
            back={"strip": 0x80000},
        )
        visit = dict(id="strip", role="down_q6", backing=0x80000, op="project", load=True, constants=32)
        payload = _payload(data, plan, tx, (visit,), {"strip": dict(address=0, size=1720)}, abi, q6_down=True)
        row, = payload["visits"]
        self.assertEqual(row["code"], (0x80000, 0x1000, 1720))
        self.assertEqual(payload["rsp_launches"], 2)
        self.assertIsNone(payload["kernel_wall_ticks"])
        self.assertEqual(payload["fixed_input"][0], (0, "down", 3))
        self.assertEqual(payload["fixed_scratch"], (0x20000, 0x207e0))
        self.assertEqual(sum(length for _, length in row["weight_tiles"])
                         + row["return_destination"]["dma_bytes"]
                         + row["activation_source"]["dma_bytes"], 27712)
        with self.assertRaisesRegex(ValueError, "Q6 down selection"):
            _payload(data, plan, tx, (visit,), {"strip": dict(address=0, size=1720)}, abi)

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
