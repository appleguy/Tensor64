"""Synthetic, CPU-only boundary, corruption and export gate tests."""
import json, math, tempfile, unittest
from pathlib import Path
from experiments.t64_quality import q16_exact_once_scorer as q
from experiments.t64_quality import q16_disjointness_gate as d

A="a"*64;B="b"*64;C="c"*64
def record(k,n):
    return ({"doc_sha256":k,"q16_tokens_excluding_eos":n,
             "source_doc_ordinal":n,"source_id":1,"utf8_bytes":n*2},
            [2+(i%31) for i in range(n)])
def sample():
    p=q.build_plan([record(A,257),record(B,256),record(C,1)],A,B)
    rows=[dict(w,policy=q.POLICY,model_checkpoint_sha256=C,arm="C0",seed=1996,
               tokenizer_sha256=B,target_nll_nats=[math.log(4)]*w["target_count"])
          for w in p["windows"]]
    return p,rows

class WindowTests(unittest.TestCase):
    def test_exact_once_boundaries(self):
        for n in (1,255,256,257,511,512,513,1025):
            ids=[2+(i%31) for i in range(n)]
            ws=list(q.windows(A,ids))
            self.assertEqual([x for _,_,y in ws for x in y],ids)
            self.assertEqual(sum(len(x) for _,x,_ in ws),n)
            self.assertEqual(len(ws),math.ceil(n/256))
            self.assertTrue(all(x==[0]+y[:-1] and w["engram_reset"] for w,x,y in ws))
    def test_receipt(self):
        p,r=sample();o=q.check_scores(p,iter(r),C,"C0",1996)
        self.assertEqual(o["target_tokens_scored"],514)
        self.assertEqual(o["windows_scored"],4)
        self.assertEqual(o["documents_scored"],3)
        self.assertAlmostEqual(o["bits_per_raw_byte"],1.0)
    def test_receipt_accepts_arbitrary_integer_seed(self):
        p,r=sample()
        seed=731204
        rows=[dict(row,seed=seed) for row in r]
        receipt=q.check_scores(p,iter(rows),C,"C0",seed)
        self.assertEqual(receipt["seed"],seed)
        with self.assertRaisesRegex(ValueError,"seed must be an integer"):
            q.check_scores(p,iter(r),C,"C0",str(seed))
    def test_corruptions_abort(self):
        p,r=sample()
        invalid=[r[:-1],r+[r[-1]],
                 [dict(r[0],start=1)]+r[1:],
                 [dict(r[0],input_sha256=A)]+r[1:],
                 [dict(r[0],target_sha256=A)]+r[1:],
                 [dict(r[0],target_nll_nats=[1])]+r[1:],
                 [dict(r[0],target_nll_nats=[float("nan")]*256)]+r[1:],
                 [dict(r[0],target_nll_nats=[-1]*256)]+r[1:],
                 [dict(r[0],seed=1997)]+r[1:],
                 [dict(r[0],policy="ROLLING")]+r[1:]]
        for case in invalid:
            with self.assertRaises(ValueError):
                q.check_scores(p,iter(case),C,"C0",1996)
    def test_specials_and_dup(self):
        for ids in ([2,0,3],[2,1,3],[]):
            with self.assertRaises(ValueError):list(q.windows(A,ids))
        with self.assertRaises(ValueError):
            q.build_plan([record(A,1),record(A,257)],A,B)

class ExportTests(unittest.TestCase):
    def setup(self,root):
        root=Path(root);exp=root/"export";exp.mkdir()
        cand={"q16_tokenizer_sha256":A,"root_manifest_sha256":B,
              "rows":[{"doc_sha256":f"{i:064x}"} for i in range(1024)]}
        mpath=exp/"export_manifest.json"
        mpath.write_text(json.dumps({"schema":"t64-public-token-slice-export-v1",
                    "tokenizer":{"sha256":A,"vocab_size":16384},
                    "privacy":{"token_ids_only":True}}))
        h=exp/"selected_doc_sha256.txt"
        h.write_text("\n".join(f"{i+5000:064x}" for i in range(10))+"\n")
        receipt={"schema":d.SCHEMA,"complete_actual_selected_training_mix":True,
             "includes_all_training_sources":True,"tokenizer_sha256":A,
             "root_manifest_sha256":B,"export_manifest_sha256":d.sha(mpath),
             "selected_doc_hashes_file":str(h),"selected_doc_hashes_sha256":d.sha(h),
             "selected_document_count":10}
        rp=exp/"receipt.json";rp.write_text(json.dumps(receipt))
        return cand,exp,rp,receipt,h
    def test_exact_disjointness(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,e,r,_,_=self.setup(tmp)
            self.assertEqual(d.audit_export(c,e,r)["exact_content_hits"],0)
    def test_overlap_and_bad_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,e,r,receipt,h=self.setup(tmp)
            h.write_text(h.read_text()+"0"*64+"\n")
            receipt.update(selected_document_count=11,selected_doc_hashes_sha256=d.sha(h))
            r.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,"heldout"):d.audit_export(c,e,r)
            receipt["export_manifest_sha256"]=C
            r.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError,"bound"):d.audit_export(c,e,r)
    def test_missing_export_and_incomplete_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            c,e,r,receipt,_=self.setup(tmp)
            receipt["includes_all_training_sources"]=False
            r.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):d.audit_export(c,e,r)
            (e/"export_manifest.json").unlink()
            with self.assertRaises(ValueError):d.audit_export(c,e,r)


class VerdictTests(unittest.TestCase):
    def test_bootstrap_go_harm_inconclusive(self):
        from experiments.t64_quality import q16_screen_verdict as v
        def receipt(arm,seed,offset):
            docs=[{"doc_sha256":f"{i:064x}","utf8_bytes":4,"scored_tokens":1,
                   "window_count":1,"nll_nats":1.0+offset} for i in range(1024)]
            return {"arm":arm,"seed":seed,"policy":q.POLICY,"plan_sha256":A,
                    "candidate_sha256":B,"tokenizer_sha256":C,"bytes_scored":4096,
                    "target_tokens_scored":1024,"windows_scored":1024,
                    "full_target_coverage":True,"documents":docs}
        def run(gain):
            r={("CE",s):receipt("CE",s,0) for s in (1996,1997)}
            r.update({("KD",s):receipt("KD",s,gain) for s in (1996,1997)})
            return v.verdict(r,draws=50)
        self.assertEqual(run(-0.02)["decision"],"SCREEN_GO_NOT_ADOPTION")
        self.assertEqual(run(0.02)["decision"],"SCREEN_HARM_TESTED_RECIPE_ONLY")
        self.assertEqual(run(0.0)["decision"],"INCONCLUSIVE")

if __name__=="__main__":unittest.main()
