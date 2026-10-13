"""No-training smoke tests for source-pinned document-disjoint role-mask corpus."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.t64_quality.build_document_disjoint_corpus_v2 import (
    build,sha_file,doc_text_spans,hash_to_val
)
from experiments.t64_quality.document_masked_sampler_v2 import (
    DocumentMaskedSamplerV2,masked_next_token_nll
)
import torch
TOK=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer")
class DocumentCorpusV2Tests(unittest.TestCase):
 def test_document_hash_role_mask_and_exact_dedup(self):
  if not TOK.is_dir():self.skipTest("private tokenizer not available")
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)
   stories=p/"stories.jsonl"
   chat=p/"dialogue.jsonl"
   a={"id":"s1","text":"A duck visits the castle and meets a wise wizard."}
   repeated={"id":"duplicate","text":a["text"]}
   b={"id":"u1","messages":[{"role":"user","content":"How big is the N64 Expansion Pak?"},{"role":"assistant","content":"It increases RDRAM from 4 to 8 MiB."}]}
   stories.write_text(json.dumps(a)+"\n"+json.dumps(repeated)+"\n")
   chat.write_text(json.dumps(b)+"\n")
   manifest=p/"source_manifest.json"
   spec={"schema":"t64-raw-document-source-list-v2",
         "tokenizer_sha256":sha_file(TOK/"tokenizer.json"),
         "source_files":[{"path":str(stories),"sha256":sha_file(stories),"family":"stories"},
                         {"path":str(chat),"sha256":sha_file(chat),"family":"dialogue"}]}
   manifest.write_text(json.dumps(spec))
   out=p/"corpus"
   rep=build(manifest,TOK,out,val_ppm=1)
   self.assertEqual(rep["duplicate_exact_removed"],1)
   self.assertEqual(rep["newly_pinned_full_documents"],2)
   self.assertEqual(sum(rep["docs_by_family_split"].values()),2)
   self.assertFalse(rep["training_sampler_document_boundary_aware_ready"])
   self.assertFalse(rep["near_duplicate_or_source_family_overlap_certified"])
   for fam in ("stories","dialogue"):
    t=out/("train_"+fam+".bin")
    masks=out/("train_"+fam+".assistant_mask.bin")
    z=np.fromfile(t,dtype=np.uint16);mask=np.fromfile(masks,dtype=np.uint8)
    self.assertEqual(len(z),len(mask))
    if fam=="dialogue":
     self.assertIn(0,set(mask))
     self.assertIn(1,set(mask))
   sampler=DocumentMaskedSamplerV2(out,"train",16,
         {"stories":.5,"dialogue":.5},eos_token_id=0,seed=1996)
   x,y,left,n=sampler.batch(8,torch.device("cpu"))
   self.assertEqual(tuple(x.shape),(8,16))
   self.assertEqual(tuple(y.shape),(8,16))
   self.assertEqual(tuple(left.shape),(8,2))
   self.assertGreater(n,0)
   self.assertTrue(torch.any(y==-100))
   self.assertTrue(torch.any(y!=-100))
   ylog=torch.randn(8,16,8192,requires_grad=True)
   masked_next_token_nll(ylog,y).backward()
   self.assertTrue(torch.isfinite(ylog.grad).all())
   with self.assertRaises(FileExistsError):
    build(manifest,TOK,out,val_ppm=1)
 def test_unpinned_or_mutated_sources_refused_before_output(self):
  if not TOK.is_dir():self.skipTest("private tokenizer not available")
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)
   src=p/"x.jsonl";src.write_text(json.dumps({"text":"some factual information"})+"\n")
   man=p/"manifest.json"
   man.write_text(json.dumps({"schema":"t64-raw-document-source-list-v2",
     "tokenizer_sha256":sha_file(TOK/"tokenizer.json"),
     "source_files":[{"path":str(src),"sha256":sha_file(src),"family":"general"}]}))
   src.write_text(src.read_text()+" ")
   with self.assertRaisesRegex(ValueError,"mutated"):
    build(man,TOK,p/"output")
   self.assertFalse((p/"output").exists())
 def test_identical_docs_share_split_independent_of_order(self):
  spans,h=doc_text_spans({"text":"foo\nbar"})
  self.assertEqual(h,doc_text_spans({"text":"foo\r\nbar"})[1])
  self.assertEqual(hash_to_val(h,30000,"s"),hash_to_val(h,30000,"s"))
  with self.assertRaises(ValueError):doc_text_spans({"text":"", "messages":[]})
if __name__=="__main__":unittest.main()
