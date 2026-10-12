"""Create-only candidate validation filtering, never an independent gold admission."""
from __future__ import annotations
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from experiments.t64_quality.prepare_quarantined_validation import generate,select_validation,sha

class ValidationCandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name);self.root=p/"data";self.root.mkdir()
        self.target=p/"candidate"
        self.queue=p/"queue.json"
        self.audits={}
        pins={}
        for name in ("tinystories","instruct"):
            tr=self.root/f"train_{name}.bin";val=self.root/f"val_{name}.bin"
            np.asarray([5,6,7,0,10,11,12,0],dtype=np.uint16).tofile(tr)
            np.asarray([10,11,12,0,20,21,22,0],dtype=np.uint16).tofile(val)
            pins[tr.name]={"sha256":sha(tr)}
            pins[val.name]={"sha256":sha(val)}
            a=p/f"{name}.json"
            a.write_text(json.dumps({"source_family":name,"validation_disjointness_proven":False,
                "val_sha256":sha(val),"train_sha256":sha(tr),
                "validation_documents_checked":2,
                "validation_documents_exactly_present_in_training":1,
                "matches":[{"validation_doc_index":0}]}))
            self.audits[name]=a
        self.queue.write_text(json.dumps({"jobs":[{"trainer_argv":["--data-dir",str(self.root)]}],
                                          "source_data_pins":pins}))
    def test_candidates_exclude_known_overlap_no_training_admission(self):
        original={(p.name,sha(p)) for p in self.root.iterdir()}
        r=generate(self.queue,self.audits,self.target)
        self.assertFalse(r["training_use_authorized"])
        self.assertFalse(r["independent_validation_approved"])
        self.assertEqual({p.name for p in self.root.iterdir()},set(x[0] for x in original))
        self.assertEqual({(p.name,sha(p)) for p in self.root.iterdir()},original)
        for x in r["family_files"].values():
            self.assertEqual(x["retained_docs_count"],1)
            self.assertEqual(x["retained_tokens"],4)
            self.assertEqual(x["excluded_doc_indices"],[0])
        with self.assertRaisesRegex(ValueError,"absent"):
            generate(self.queue,self.audits,self.target)
    def test_bad_pin_prevents_directory_creation(self):
        q=json.loads(self.queue.read_text())
        q["source_data_pins"]["train_instruct.bin"]["sha256"]="f"*64
        self.queue.write_text(json.dumps(q))
        with self.assertRaisesRegex(ValueError,"pinned"):
            generate(self.queue,self.audits,self.target)
        self.assertFalse(self.target.exists())
    def test_missing_exclusion_rejected(self):
        audit=self.audits["instruct"]
        obj=json.loads(audit.read_text());obj["matches"]=[]
        audit.write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,"cardinality"):
            generate(self.queue,self.audits,self.target)
    def test_select_invalid_doc_index_rejected(self):
        with self.assertRaisesRegex(ValueError,"in-range"):
            select_validation(self.root/"val_instruct.bin",{7},2)
if __name__=="__main__":unittest.main()
