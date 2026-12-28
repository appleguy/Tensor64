"""Check reader/state lifetimes independently of the scheduling price."""
from dataclasses import replace
from importlib.util import find_spec
import unittest

from .native_klm import RECIPES
from .native_klm_hybrid import inputs, priced, SITES, WORK
from .native_klm_margin import witness
from .scaled_graph import graph


class SiteTest(unittest.TestCase):
    def test_no_shared_or_first_value_site(self):
        for sites in ((0,), (-1,), (2,2), (24,), (2.5,)):
            with self.assertRaises(ValueError):
                replace(RECIPES["S5"], delta_sites=sites)


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class HybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = inputs(dict(records=[dict(id="made-up", prompt_tokens=8, length=1,
                                         token_count=0, stop=2, reason="eos")]))

    def test_packing_and_live_buffers(self):
        s5, g = (self.p["cases"][name]["budget"] for name in ("s5","gdn2"))
        self.assertEqual(g["attention_spans"], {96:12,128:6})
        self.assertEqual(g["kv16"], s5["kv16"]-6*96*2*128*2)
        self.assertEqual(g["first_value"], 256)
        self.assertEqual(g["canon16"], 18*2*(512+128+128)*2)
        # Six square and four skinny W4 matrices; includes O once per block.
        per_site = (6*512*512+4*64*512)//2048*1032
        prior_site = 2*(512+128)*512//2048*1032
        self.assertEqual(g["matrix_bytes"]["delta"], 6*per_site)
        self.assertEqual(g["pi_bytes"]-s5["pi_bytes"], 6*(per_site-prior_site))
        self.assertEqual(g["cart_bytes"]-s5["cart_bytes"], 6*(per_site-prior_site+702*4))
        self.assertEqual(g["matrix_bytes"]["ffn"], s5["matrix_bytes"]["ffn"])
        self.assertEqual(g["lookup_bytes"], s5["lookup_bytes"])
        fp = g["storage"]["fp32"]
        self.assertEqual(fp["matrix_bytes"], 6*8*64*64*4)
        self.assertEqual(fp["conv_bytes"], 6*3*3*512*4)
        self.assertEqual(fp["updated_all_free"], fp["strict_free"]-fp["matrix_bytes"])
        self.assertEqual(fp["updated_site_free"], fp["strict_free"]-8*64*64*4)
        self.assertEqual(fp["strict_free"], s5["strict_free"]-WORK-
                         6*(4*8*64*64+3*3*512*4-96*512-3072+2808))
        self.assertGreater(fp["updated_all_free"],0)
        self.assertGreater(g["free_56mib"],0)

    def test_model_sites_and_first_value(self):
        self.assertEqual(SITES,(2,6,10,14,18,22))
        g = graph("S1",128,dense=replace(RECIPES["S5"], delta_sites=SITES))
        names = {attrs.get("name"):n for n,attrs in g.nodes(data=True)}
        for i in range(24):
            node = f"visit{i:02}"
            self.assertEqual(g.nodes["value:"+node+".ffn.down.weight"]["shape"],[512,1664])
            self.assertEqual(node+".recurrence" in names,i in SITES)
            self.assertEqual(node+".attn" in names,i not in SITES)
            if i in SITES:
                for channel in ("q","k","v"):
                    self.assertEqual(g.graph["output_metadata"][node+"."+channel+"_conv.present"]["shape"],
                                     [3,512])
                self.assertEqual(g.graph["output_metadata"][node+".matrix.present"]["shape"],[8,64,64])
                self.assertEqual(g.nodes["value:"+node+".g1.bias"]["shape"],[512])
                self.assertEqual(g.nodes["value:"+node+".out_gain"]["shape"],[64])
            elif i:
                self.assertTrue(g.has_edge(names["visit00.v_canon"],names[node+".reuse_v"]))

    def test_paid_once_and_output_dependency(self):
        for label in ("fp32_low","fp32_high","fixed_high"):
            c = priced(self.p,label)
            tasks = {t.name:t for t in c["tasks"]}
            mixes = [t for t in c["tasks"] if t.name.endswith(".mixer")]
            self.assertEqual(len(mixes),6)
            for t in mixes:
                self.assertEqual("rsp" in t.resources,label.startswith("fixed"))
                self.assertTrue(any(t.name in job.depends_on for job in tasks.values()))
            for n in (32,128):
                w = witness(self.p,c,n)
                self.assertEqual(w["explicit_joins"],sum(self.p["cases"]["gdn2"]["budget"]["matrix_requests"].values()))
                self.assertGreater(w["makespan_ms"],witness(self.p,priced(self.p,"free"),n)["makespan_ms"])
