"""CPU-only regression checks for quality corpus normalization and source-group v2 split."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from experiments.t64_quality.build_document_disjoint_corpus_v2 import build, sha_file, hash_to_val
from experiments.t64_quality.normalize_quality_sources_v3 import prepare, nearhash

class QualitySourcesV3Tests(unittest.TestCase):
 def test_wikipedia_reference_and_dialogue_shapes(self):
  d=prepare("wikipedia_en0",{"id":"7","title":"Nintendo 64",
    "text":("Nintendo 64 console employs MIPS instructions with a cartridge interface and system memory bus. "
            "Developers consider graphics throughput, texture filtering, audio output, peripheral controllers, "
            "game programming methods, expansion capabilities, storage bandwidth, and timing constraints. "
            "Instruction caching and vector processing influence performance when interactive applications "
            "combine geometry calculations, animation, sampling, synchronization, and rendering. ")*4,
    "url":"https://en.wikipedia.org/wiki/Nintendo_64"},0)
  self.assertIsNotNone(d)
  self.assertTrue(d[2].startswith("wikipedia_en:7"))
  s=prepare("ultrachat_sft0",{"prompt_id":"abc",
    "messages":[{"role":"user","content":"Explain why buses need arbitration."},
                {"role":"assistant","content":"Shared buses require arbitration so that two controllers cannot drive different signals simultaneously. Each transfer receives bus ownership."}]},0)
  self.assertIsNotNone(s)
  self.assertEqual(s[0]["messages"][1]["role"],"assistant")
  self.assertEqual(nearhash(s[1]),nearhash(s[1]))
 def test_source_group_split_cohesion_and_required_field(self):
  tok=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/frozen8k_tokenizer_with_metadata_v1")
  if not tok.is_dir():self.skipTest("private frozen tokenizer unavailable")
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);src=p/"general.jsonl"
   rows=[{"id":"a","text":"A spacecraft uses thrust to change momentum.","source_group":"same-origin"},
         {"id":"b","text":"An orbit is a balance of gravity and forward motion.","source_group":"same-origin"}]
   src.write_text("".join(json.dumps(r)+"\n" for r in rows))
   man=p/"manifest.json"
   payload={"schema":"t64-raw-document-source-list-v2",
    "require_source_groups":True,"tokenizer_sha256":sha_file(tok/"tokenizer.json"),
    "source_files":[{"path":str(src),"family":"general","sha256":sha_file(src)}]}
   man.write_text(json.dumps(payload))
   rep=build(man,tok,p/"compiled",val_ppm=200000)
   self.assertTrue(rep["source_group_split_verified"])
   self.assertEqual(rep["source_group_count"],1)
   self.assertEqual(sum(rep["docs_by_family_split"].values()),2)
   self.assertIn(2,rep["docs_by_family_split"].values())
   with tempfile.TemporaryDirectory() as tmp:
    src2=Path(tmp)/"bad.jsonl";src2.write_text(json.dumps({"text":"No provenance"})+"\n")
    payload["source_files"]=[{"path":str(src2),"sha256":sha_file(src2),"family":"general"}]
    man.write_text(json.dumps(payload))
    with self.assertRaisesRegex(ValueError,"source_group"):
     build(man,tok,p/"should_fail",val_ppm=10000)
if __name__=="__main__":unittest.main()
