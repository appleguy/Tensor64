"""Regression tests for read-only train throughput from JSONL progress."""
from __future__ import annotations
import json,tempfile,unittest
from pathlib import Path
from experiments.t64_quality import training_speed_audit as t

def make_meta():
    return {"args":{"steps":"1000","qat_start_frac":"0.5","batch_size":"2","seq_len":"8",
                    "grad_accum":"1","log_every":"100"},
            "arch_config":{"loops":3,"use_moe":False,"kv_share_loops":True}}
def make_records():
    out=[]
    for k in range(1,11):
        step=k*100
        rec={"step":step,"tokens_seen":step*16,"time":f"2026-10-11T12:{k-1:02d}:00-07:00",
             "tok_s":26.67}
        if k%5==0:rec["checkpoint"]="ckpt.pt"
        if k%2==0:rec["val_nll_fineweb"]=3.0
        out.append(rec)
    return out

class SpeedAuditTests(unittest.TestCase):
    def test_source_rates_and_qat_split(self):
        result=t.summarize(make_records(),make_meta())
        self.assertEqual(result["qat_start_step"],500)
        self.assertTrue(result["completed"])
        self.assertEqual(result["last_step"],1000)
        self.assertEqual(result["phase_rates"]["pre_qat"]["intervals"],3)
        self.assertEqual(result["phase_rates"]["qat_transition"]["intervals"],1)
        self.assertEqual(result["phase_rates"]["post_qat"]["intervals"],5)
        self.assertAlmostEqual(result["phase_rates"]["pre_qat"]["inclusive_tokens_per_second"],26.7)
        self.assertTrue(result["not_an_inference_benchmark"])
    def test_loader_rejects_non_monotonic(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"progress.jsonl"
            a=make_records();a[1]["step"]=a[0]["step"]
            p.write_text("".join(json.dumps(row)+"\n" for row in a))
            with self.assertRaisesRegex(ValueError,"non-monotonic"):
                t.load_records(p)
    def test_accounting_mismatch_fails(self):
        a=make_records();a[4]["tokens_seen"]+=1
        with self.assertRaisesRegex(ValueError,"token accounting"):
            t.summarize(a,make_meta())
    def test_distributed_token_accounting_uses_global_batch(self):
        meta=make_meta();meta["distributed"]={"world_size":2}
        records=make_records()
        for row in records:
            row["tokens_seen"] *= 2
        result=t.summarize(records,meta)
        self.assertEqual(result["world_size"],2)
        self.assertEqual(result["global_batch_tokens_per_step"],32)
    def test_create_only_and_hash_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/"run1";run.mkdir()
            (run/"progress.jsonl").write_text("".join(json.dumps(row)+"\n" for row in make_records()))
            (run/"run_meta.json").write_text(json.dumps(make_meta()))
            before=[t.sha(p) for p in [run/"progress.jsonl",run/"run_meta.json"]]
            result=t.analyze_dir(run)
            self.assertEqual(result["run_name"],"run1")
            self.assertEqual(result["model_config"]["kv_share_loops"],True)
            self.assertEqual(before,[t.sha(p) for p in [run/"progress.jsonl",run/"run_meta.json"]])
    def test_interval_includes_eval_metadata_not_ignored(self):
        r=t.summarize(make_records(),make_meta())
        vals=r["phase_rates"]
        self.assertGreater(vals["post_qat"]["inclusive_tokens_per_second"],0)
        self.assertLess(vals["post_qat"]["steady_interval_count"],vals["post_qat"]["intervals"])
if __name__=="__main__":unittest.main()
