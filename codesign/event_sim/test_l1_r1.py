"""Host tests of causal R1 decode and direct-to-retained expert panels."""
import unittest
from . import l1_tick as T
from .l1_r1 import Policy, TILE, simulate, simulate_document
from trainer_core.l1.architecture import R1Architecture


class R1Test(unittest.TestCase):
    def test_model_identity_and_physical_plan(self):
        program = R1Architecture(128)
        doc = program.document()
        info, _, graph = simulate_document(doc, identity=program.identity())
        self.assertEqual(info["model"], program.identity())
        self.assertEqual(info["traffic"]["projection_mac"], 52_494_336)
        self.assertEqual(info["traffic"]["weight_pi"], 13_737_984)
        read_slots = [v["slot"] for k,v in graph.labels.items() if k.endswith(".read.kdot0.rsp")]
        self.assertEqual(read_slots, [6, 11, 16])
        with self.assertRaises(ValueError):
            simulate_document(doc, identity=R1Architecture(64).identity())
        doc["visits"][11]["history"] = 6
        with self.assertRaises(ValueError):
            simulate_document(doc)

    def test_frozen_probes(self):
        for f,rate,wall in [(64,120.66,1011.954),(128,120.66,1041.311),
                            (128,200,944.404),(128,250,917.043)]:
            a,s,g = simulate(T.Config(shape="deep512",adapters="both",gemv_mmac=rate),refinement=f)
            self.assertEqual(a["wall_ms"],wall)
            self.assertEqual(a["config"]["profile"],"e3fix")
            self.assertEqual(a["traffic"]["weight_pi"],13737984)
            self.assertEqual(a["traffic"]["requests"],206)
            self.assertEqual(a["allocation"]["layers"],18)
            self.assertEqual(a["allocation"]["rdram_margin"],60520+(128-f)*774)
            self.assertEqual(a["allocation"]["model_rom"],64561168-(128-f)*774)
            self.assertEqual(a["allocation"]["after_program"],450544+(128-f)*774)
            self.assertEqual(sum(v['stage']=='rope_kv' for v in g.labels.values()),18)
            index = {span.name:span for span in s.spans}
            for p in range(3):
                key = f"p{p}.E"
                self.assertLessEqual(index[key+".read.res1"].end,index[key+".route"].start)
                self.assertIn(key+".read.res1",index[key+".res2"].dependencies)
                self.assertNotIn(key+".read.append",index)
                self.assertEqual(g.labels[key+".read.kdot0.rsp"]["slot"],6+5*p)

    def test_unconstrained_replay(self):
        base = simulate()[0]
        routes = [[[4,8] for _ in range(5)],[[1,4] for _ in range(5)],[[4,2] for _ in range(5)]]
        for letters,spare,bill in (("","E",0),("E","",384),("DE","C",768),("CDE","",1184)):
            policy=Policy.replay(routes,letters,spare)
            result,s,g = simulate(policy=policy)
            index={span.name:span for span in s.spans}
            for t in s.spans:
                self.assertTrue(all(index[d].end<=t.start for d in t.dependencies))
                v=g.labels[t.name]
                if v["stage"]=="retained":
                    self.assertLessEqual(index[v["route"]].end,t.start)
                    src=index[next(d for d in t.dependencies if d.endswith(".pi"))]
                    self.assertEqual(v["addr"],g.labels[src.name]["addr"])
                    self.assertEqual(v["bytes"],g.labels[src.name]["bytes"])
                    self.assertTrue(v["addr"]%8==0)
            b=result["traffic"]
            hits=2*(len(letters)*384+len(spare)*56)
            self.assertEqual(b["weight_pi"],13737984+(bill-hits)*TILE)
            self.assertEqual(b["retained_bytes"],hits*TILE)
            self.assertEqual(b["projection_mac"],52494336)
            for k in ("attention_sp_bytes","attention_dmas"):
                self.assertEqual(b[k],base["traffic"][k])
            self.assertEqual(result["allocation"]["rdram_margin"],60520-len(spare)*56*TILE)

    def test_invalid_cache_hits(self):
        for labels in [("I","",()),("DE","E",()),("A","",("p1.A.e0","p1.A.e1")),
                       ("A","",("p2.B.e0",)),("A","",("p0.A.e0",))]:
            with self.assertRaises(ValueError):Policy(*labels)
