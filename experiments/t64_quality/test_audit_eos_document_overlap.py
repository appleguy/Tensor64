"""Hash-bound full-document overlap regression tests; no source-text decoding."""
import tempfile, unittest
from pathlib import Path
import numpy as np
from experiments.t64_quality.audit_eos_document_overlap import audit,sha_file,documents

class EOSOverlapTests(unittest.TestCase):
    def write(self,dir,name,values):
        p=Path(dir)/name
        np.asarray(values,dtype=np.uint16).tofile(p)
        return p
    def test_detects_full_docs_and_excludes_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            a=self.write(folder,"train.bin",
                         [10,11,12,13,0,20,21,22,23,0,30,31,32,33,0])
            b=self.write(folder,"val.bin",
                         [20,21,22,23,0,50,51,52,53,0,31,32,33,0])
            result=audit(a,b,sha_file(a),sha_file(b),min_tokens=4)
            self.assertEqual(result["validation_documents_exactly_present_in_training"],1)
            self.assertEqual(result["validation_documents_checked"],3)
            self.assertEqual(result["validation_tokens_in_whole_doc_exact_matches"],5)
            self.assertFalse(result["validation_disjointness_proven"])
    def test_hash_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            a=self.write(folder,"train.bin",[5,6,7,0])
            b=self.write(folder,"val.bin",[5,6,7,0])
            with self.assertRaisesRegex(ValueError,"SHA256"):
                audit(a,b,"f"*64,sha_file(b),min_tokens=4)
    def test_no_match_does_not_approve_training(self):
        with tempfile.TemporaryDirectory() as folder:
            a=self.write(folder,"train.bin",[5,6,7,0])
            b=self.write(folder,"val.bin",[5,6,8,0])
            r=audit(a,b,sha_file(a),sha_file(b),min_tokens=4)
            self.assertFalse(r["training_admission"])
            self.assertFalse(r["validation_disjointness_proven"])
    def test_document_boundary_and_tiny_suppression(self):
        x=np.asarray([1,0,2,3,4,0,5,6,7,8],dtype=np.uint16)
        self.assertEqual(list(documents(x,0,min_tokens=4)),[(1,2,6),(2,6,10)])
if __name__=="__main__":unittest.main()
