"""Prompt batching must preserve all histories and every last-reader lease."""
from importlib.util import find_spec
import json
import unittest

from .native_klm_curve import live_cost
from .native_klm_hybrid import priced
from .native_klm_pipeline import overlap_jobs
from .native_klm_prefill import inputs, lower, pilot_terms, profile, split, workspace
from .resource_dag import schedule_tasks


class ChunkTest(unittest.TestCase):
    def test_prefix_ends_before_overwriting_local_slots(self):
        self.assertEqual(list(split(51,32)), [(1,32,False), (33,19,True)])
        self.assertEqual(list(split(98,32))[-3:], [(65,32,False),(97,1,False),(98,1,True)])
        for length in range(1,129):
            chunks = list(split(length,16))
            self.assertEqual(sum(n for _,n,_ in chunks), length)
            self.assertEqual(sum(last for _,_,last in chunks), 1)
        self.assertEqual(workspace(False)["stride"], 20480)
        self.assertEqual(workspace(True)["stride"], 22528)

    def test_pilot_count_includes_sp(self):
        self.assertEqual(pilot_terms("pilot_shared",8),
                         dict(pilot_count=72796,pilot_groups=1,pilot_sp_bytes=17728,
                              pilot_sp_requests=19))
        p = pilot_terms("pilot_reload",13)
        self.assertEqual(p["pilot_count"],83704+43014+12385)
        self.assertEqual(p["pilot_sp_requests"], 3*3+16*13)

    @unittest.skipUnless(find_spec("onnx"), "install ONNX")
    def test_paired_panels_fix_prompt_order(self):
        a = dict(id="turn",prompt_tokens=3,length=1,token_count=0,stop=2,reason="eos")
        b = dict(a,length=3,token_count=2)
        p = inputs(dict(s5=dict(records=[a]),s6=dict(records=[b])),dense_pair=True)
        self.assertEqual(p["panel"]["pairs"],[(3,1)])
        self.assertEqual(p["s6_lengths"]["pairs"],[(3,3)])
        src = p["cases"]["s6"]
        self.assertEqual(len(src["attention"]),32)
        self.assertEqual(src["budget"]["matrix_bytes"]["ffn"],28532736)
        self.assertEqual(src["allocation"]["stride"],16384)
        self.assertEqual(src["allocation"]["free"][32],362352)
        case = priced(json.loads(json.dumps(p)),"s6",launch=112)
        hot, cold, grouped = (profile(src,case,clock,1,3,True,p,"s6")
                              for clock in ("stripes","cold_stripes","cold_vectors"))
        self.assertEqual(hot["body_calls"],3*(hot["matrix_reads"]-33))
        self.assertEqual(hot["pi_bytes"],cold["pi_bytes"])
        self.assertEqual(cold["cpu"]-hot["cpu"],cold["spill"])
        self.assertEqual(cold["cpu"],grouped["cpu"])
        with self.assertRaisesRegex(ValueError,"mismatched prompts"):
            inputs(dict(s5=dict(records=[a]),s6=dict(records=[dict(b,id="other")])),dense_pair=True)


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = dict(records=[dict(id="short",prompt_tokens=9,length=4,stop=2,
                                 reason="eos",token_count=3)])
        cls.packet = json.loads(json.dumps(inputs(doc)))

    def test_one_row_reproduces_both_outputs(self):
        for label in ("s5", "fp32_low", "fp32_high"):
            for clock, launch in (("matched",None), ("dispatch",112)):
                case = priced(self.packet,label,launch=launch)
                src = self.packet["cases"]["s5" if label=="s5" else "gdn2"]
                for pos in (1,51,128):
                    target = live_cost(case,self.packet["resources"],pos)
                    for last, value in zip((True,False),target):
                        result = profile(src,case,clock,pos,1,last,self.packet)
                        self.assertEqual(result["ticks"],value)
                        self.assertEqual(result["w8_pi"],(4224*516 if last else 0))
                        self.assertEqual(result["lexical_pi"],0 if pos==1 else 320)

    def test_chunk_uses_one_slab_and_one_causal_update_per_input(self):
        case = priced(self.packet,"fp32_low",launch=112)
        tasks = list(lower(case,1,4,True,repeat=True))
        by = {t.name:t for t in tasks}
        self.assertEqual(len(by),len(tasks))
        attn = next(iter(case["attention"]))
        self.assertEqual(by[attn+".qk.part0@2"].depends_on,(attn+".av@1",))
        self.assertEqual(by[attn+".qk.part0"].depends_on,(attn+".av@3",))
        self.assertEqual(sum(".mixer" in name for name in by),24)
        mix = next(t.name for t in tasks if t.name.endswith(".mixer"))
        self.assertEqual(by[mix].depends_on,(mix+"@3",))
        first = next(t.name.removesuffix(".pi.wire") for t in tasks
                     if t.name.endswith(".pi.wire") and not t.name.startswith(tuple(case["readout"])))
        self.assertEqual(by[first+".finish"].depends_on[0], first+".rsp")
        self.assertEqual(by[first+".rsp.dispatch"].depends_on,(first+".rsp@3",))
        self.assertTrue(any(first+".finish" in t.depends_on for t in tasks
                            if t.name.endswith(".pi.issue")))
        src = self.packet["cases"]["gdn2"]
        cost = profile(src,case,"dispatch",1,4,True,self.packet)
        self.assertEqual(cost["lexical_pi"],(0+1+4+8)*40)
        self.assertEqual(cost["pi_bytes"],44322632-4424+4*4104+13*40)
        self.assertEqual(cost["dispatches"],4*856+33)
        self.assertEqual(cost["body_calls"],4*856)
        self.assertEqual(cost["matrix_reads"],889)
        self.assertGreater(cost["reservation"],cost["wire"])
        self.assertEqual(src["allocation"]["free"]["32"],233184)
        with self.assertRaises(ValueError):
            list(lower(case,96,2,True,repeat=True))

    def test_overlap_uses_only_resident_bytes_and_previous_history(self):
        label = "fp32_low"
        case = priced(self.packet,label,launch=112)
        src = self.packet["cases"]["gdn2"]
        jobs = list(lower(case,5,4,True,repeat=True))
        streamed = overlap_jobs(jobs,case,src,5,4,label,self.packet,64,38,False)
        by = {t.name:t for t in streamed}
        signed = schedule_tasks(streamed,self.packet["resources"])
        ends = {s.name:s for s in signed.spans}
        self.assertEqual(sum(t.ticks for t in streamed)-sum(t.ticks for t in jobs),
                         6*4*63*38)
        self.assertEqual(sorted(t.name for t in streamed if "pi" in t.resources),
                         sorted(t.name for t in jobs if "pi" in t.resources))
        for t in streamed:
            name = t.name
            if name.endswith(".finish") and name.split(".")[0] in src["visits"]:
                self.assertIn(name+"@7",by[name.removesuffix(".finish")+".rsp.dispatch"].depends_on)
            if name.endswith(".KVAppend"):
                same = src["visits"][name.split(".")[0]]
                attn, = [x for x in case["attention"] if src["visits"][x] == same]
                self.assertLessEqual(ends[attn+".av@7"].end, ends[name].start)
            if name.endswith(".mixer"):
                self.assertLessEqual(ends[name+"@7"].end, ends[name+".stripe0"].start)
                self.assertLessEqual(ends[name+"@5"].end, ends[name+"@6.stripe0"].start)

    def test_overlap_reuses_pi_and_does_not_change_compute(self):
        for label in ("s5","fp32_low"):
            case = priced(self.packet,label,launch=112)
            src = self.packet["cases"]["s5" if label=="s5" else "gdn2"]
            a,b = (profile(src,case,clock,1,4,True,self.packet,label)
                   for clock in ("dispatch","stripes"))
            for key in ("matrix_reads","pi_bytes","body_calls","dispatches","rsp","wire"):
                self.assertEqual(a[key], b[key])
            self.assertGreater(b["cpu_visit_overlap"],a["cpu_visit_overlap"])
            self.assertEqual(b["cpu"]-a["cpu"],0 if label=="s5" else 6*4*63*38)

    def test_cpu_wait_preserves_service_and_reader_fences(self):
        label = "fp32_low"
        case = priced(self.packet,label,launch=112)
        src = self.packet["cases"]["gdn2"]
        for size in (1,4):
            costs = {k:profile(src,case,k,1,size,True,self.packet,label)
                     for k in ("stripes","poll_stripes","half_stripes","poll_batch","poll_rows")}
            base = costs["stripes"]
            for row in costs.values():
                for field in ("body_rsp","rsp","wire","dispatches","pi_bytes","matrix_reads"):
                    self.assertEqual(row[field],base[field])
            blocked = costs["poll_stripes"]
            self.assertEqual(blocked["cpu"]-base["cpu"],base["body_rsp"])
            self.assertEqual(blocked["mixer_overlap"],0)
            self.assertEqual(blocked["cpu_visit_overlap"],0)
            diff = costs["half_stripes"]["cpu"]-base["cpu"]
            self.assertLessEqual(2*diff,base["body_rsp"])
            self.assertLessEqual(base["body_rsp"]-2*diff,base["body_calls"])
            if size == 1:
                self.assertEqual(costs["poll_rows"]["ticks"],blocked["ticks"])
                self.assertEqual(costs["poll_batch"]["ticks"],blocked["ticks"])
