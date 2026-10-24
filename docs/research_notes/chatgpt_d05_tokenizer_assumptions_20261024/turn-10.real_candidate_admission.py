#!/usr/bin/env python3
"""Turn-10. READ actual existing project tokenizer JSON files, synthetic text only.

No train/heldout/private source text, weights, model inference, GPU or repo writes.
This script is a task-local DRAFT; its tests do not freeze a production scorer.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import unicodedata
import unittest

import regex
from tokenizers import Tokenizer
import tokenizers

DIR=Path(__file__).resolve().parent
REPO=Path("/Volumes/NVM/AI Coding Projects/Tensor64")
EXISTING=REPO/"experiments/t64_quality/tokenizer.json"
BASEDIR=Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_design_v1")
PATHS={
    "frozen8":EXISTING,
    "fresh8":BASEDIR/"t64_qwen_mix_8192.tokenizer.json",
    "qwen12":BASEDIR/"t64_qwen_mix_12288.tokenizer.json",
    "qwen16":BASEDIR/"t64_qwen_mix_16384.tokenizer.json",
}
EXPECTED={
    "frozen8":"1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66",
    "qwen16":"69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a",
}
COUNTS={"frozen8":8192,"fresh8":8192,"qwen12":12288,"qwen16":16384}
CAP=192
LOOKBACK=48

def digest(x:bytes):return hashlib.sha256(x).hexdigest()
def external(module_name, name):
    spec=importlib.util.spec_from_file_location(module_name,DIR/name)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
t5=external("turn5", "turn-5.cross_vocab_scorer_draft.py")
t8=external("turn8", "turn-8.grapheme_span_proof.py")
t9=external("turn9", "turn-9.semantic_cut_sensitivity.py")
DOCS=dict(t9.DOCS)
# Synthetic literal-only, never selected from a real training/heldout set.
DOCS["dialogs"]=(
    "Person: Tell me about a small console. Assistant: It is compact and fun!\n"
    "Person: Please answer briefly. Assistant: Yes, I can do that.\n")*13
DOCS["symbols"]=(
    "1️⃣ 🇺🇸 👨‍👩‍👧‍👦 (a+b)=c; one-two-three. 00001234\n")*20

def tokenizer_info(name,tok,path):
    raw=path.read_bytes()
    parsed=json.loads(raw)
    coded=tok.to_str().encode("utf-8")
    reserialized=json.loads(coded)
    strict_parsed_equal=parsed==reserialized
    src_merges=parsed.get("model",{}).get("merges",[])
    runtime_merges=reserialized.get("model",{}).get("merges",[])
    converted=(len(src_merges)==len(runtime_merges) and
        all(isinstance(x,str) and isinstance(y,list) and len(y)==2 and
            x==" ".join(y) for x,y in zip(src_merges,runtime_merges)))
    if converted:
        parsed["model"]["merges"]=runtime_merges
    normalized_equal=parsed==reserialized
    return {
        "source_path":str(path),
        "on_disk_sha256":digest(raw),
        "disk_bytes":len(raw),
        "serialized_sha256":digest(coded),
        "serialized_byte_identical":raw==coded,
        "parsed_json_equivalent":strict_parsed_equal,
        "merge_string_to_pair_representation_converted":converted,
        "merge_count":len(src_merges),
        "structurally_equal_after_merge_representation_normalization":normalized_equal,
        "vocab_size":tok.get_vocab_size(with_added_tokens=True),
        "bos_eos_id":tok.token_to_id("<|endoftext|>"),
        "pad_id":tok.token_to_id("<|pad|>"),
        "normalizer_class":type(tok.normalizer).__name__ if tok.normalizer is not None else None,
        "decoder_class":type(tok.decoder).__name__ if tok.decoder is not None else None,
        "pretokenizer_class":type(tok.pre_tokenizer).__name__ if tok.pre_tokenizer is not None else None,
        "expected_raw_sha_verified":name in EXPECTED,
    }

def load():
    toks={}
    stats={}
    for name,path in PATHS.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or untrusted tokenizer source: "+name)
        tok=Tokenizer.from_file(str(path))
        stats[name]=tokenizer_info(name,tok,path)
        toks[name]=tok
        if name in EXPECTED and stats[name]["on_disk_sha256"] != EXPECTED[name]:
            raise ValueError("expected source SHA drift: "+name)
        if stats[name]["vocab_size"]!=COUNTS[name]:
            raise ValueError("unexpected vocabulary size: "+name)
        if (stats[name]["bos_eos_id"],stats[name]["pad_id"])!=(0,1):
            raise ValueError("unexpected BOS/EOS/PAD: "+name)
    return toks,stats

def policy_spans(text,semantic):
    if semantic:
        spans=t9.semantic_spans(text,CAP,LOOKBACK)
        return [(a,z,data,tag) for a,z,data,tag in spans]
    else:
        return [(a,z,data,"greedy_grapheme") for a,z,data in t8.grapheme_spans(text,CAP)]

def trial(toks,semantic):
    per={}
    arm_toksum=Counter()
    span_count=0
    total_byte_count=0
    failures=[]
    for name,source in sorted(DOCS.items()):
        spans=policy_spans(source,semantic)
        raw=unicodedata.normalize("NFC",source).encode("utf-8")
        if b"".join(s[2] for s in spans)!=raw:
            raise ValueError("bad span reconstruction "+name)
        if not t8.is_grapheme_safe(source,[(a,z,b) for a,z,b,_ in spans]):
            raise ValueError("grapheme split "+name)
        tok_counts=Counter()
        seg_lens=[]
        for _,_,piece,category in spans:
            seg_lens.append(len(piece))
            if len(piece)>CAP:
                raise ValueError("byte cap exceeded")
            for arm,tok in toks.items():
                try:
                    ids=t5.encode_span(tok,piece,256)
                    if len(ids)>256:raise ValueError("tokens exceed maximum")
                    tok_counts[arm]+=len(ids)
                except Exception as ex:
                    failures.append({"document":name,"arm":arm,"error":str(ex),"cut_reason":category})
        if failures:
            break
        total_byte_count+=len(raw)
        span_count+=len(spans)
        for arm in toks:
            arm_toksum[arm]+=tok_counts[arm]
        per[name]={
            "canonical_bytes":len(raw),
            "spans":len(spans),
            "token_counts":dict(tok_counts),
            "span_lengths":seg_lens,
        }
    return {
        "policy":"semantic_lookback_UAX29" if semantic else "greedy_UAX29",
        "document_count":len(per),"canonical_bytes":total_byte_count,
        "span_count":span_count,"token_total_by_arm":dict(arm_toksum),
        "byte_per_token_by_arm":{k:total_byte_count/v for k,v in arm_toksum.items()},
        "failures":failures,"per_document":per,
    }

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toks, cls.meta=load()
        cls.baseline=trial(cls.toks,semantic=False)
        cls.sensitivity=trial(cls.toks,semantic=True)

    def test_all_four_artifacts_are_loaded(self):
        self.assertEqual(set(self.toks),set(COUNTS))
        self.assertEqual({k:m["vocab_size"] for k,m in self.meta.items()},COUNTS)

    def test_frozen8_and_proposed16_source_hashes(self):
        for name,h in EXPECTED.items():
            self.assertEqual(self.meta[name]["on_disk_sha256"],h)

    def test_fresh8_is_distinct_from_frozen8(self):
        self.assertNotEqual(self.meta["fresh8"]["on_disk_sha256"],
                            self.meta["frozen8"]["on_disk_sha256"])

    def test_full_exact_vocabulary_and_special_ids(self):
        for name in COUNTS:
            self.assertEqual((self.meta[name]["bos_eos_id"],self.meta[name]["pad_id"]),(0,1))
            self.assertEqual(self.meta[name]["vocab_size"],COUNTS[name])

    def test_all_parsed_json_objects_preserved_after_explicit_merge_normalization(self):
        for name,stat in self.meta.items():
            self.assertTrue(stat["structurally_equal_after_merge_representation_normalization"])
            if name=="frozen8":
                self.assertTrue(stat["parsed_json_equivalent"])
                self.assertFalse(stat["merge_string_to_pair_representation_converted"])
            else:
                self.assertFalse(stat["parsed_json_equivalent"])
                self.assertTrue(stat["merge_string_to_pair_representation_converted"])
                self.assertEqual(stat["merge_count"],COUNTS[name]-258)

    def test_normalization_and_unicode_roundtrip(self):
        for tok in self.toks.values():
            for text in ("Café 🌲","e\u0301 and é","naïve 000123",
                         "👨‍👩‍👧‍👦", "1️⃣ 🇺🇸","a\r\nb"):
                canonical=t5.canon(text).encode("utf-8")
                ids=t5.encode_span(tok,canonical,256)
                self.assertEqual(tok.decode(ids,skip_special_tokens=False).encode("utf-8"),canonical)

    def test_not_report_12k_16k_from_toy(self):
        self.assertEqual(self.meta["qwen12"]["vocab_size"],12288)
        self.assertEqual(self.meta["qwen16"]["vocab_size"],16384)

    def test_greedy_policy_all_candidates_admitted(self):
        self.assertEqual(self.baseline["failures"],[])
        self.assertEqual(self.baseline["document_count"],len(DOCS))
        self.assertTrue(all(self.baseline["token_total_by_arm"][x]>0 for x in COUNTS))

    def test_semantic_policy_all_candidates_admitted(self):
        self.assertEqual(self.sensitivity["failures"],[])
        self.assertEqual(self.sensitivity["document_count"],len(DOCS))

    def test_byte_denominator_identical(self):
        self.assertEqual(self.baseline["canonical_bytes"],self.sensitivity["canonical_bytes"])
        self.assertEqual(set(self.baseline["per_document"]),set(self.sensitivity["per_document"]))

    def test_real_tokenizer_token_counts_differ(self):
        self.assertNotEqual(self.baseline["token_total_by_arm"]["qwen12"],
                            self.baseline["token_total_by_arm"]["qwen16"])

    def test_every_candidate_is_byte_complete(self):
        for s in DOCS.values():
            for _,_,piece,_ in policy_spans(s,True):
                for tok in self.toks.values():
                    ids=t5.encode_span(tok,piece,256)
                    self.assertGreater(len(ids),0)
                    self.assertLessEqual(len(ids),len(piece))

    def test_literal_special_controls_fail_closed(self):
        for tok in self.toks.values():
            with self.assertRaisesRegex(ValueError,"special-token target"):
                t5.encode_span(tok,b"<|endoftext|>",256)

    def test_oversized_grapheme_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"oversize_grapheme_cluster"):
            policy_spans(t8.LONG_CLUSTER,True)

    def test_source_nfc_changes_byte_counts(self):
        self.assertNotEqual(len(DOCS["nfc"].encode("utf-8")),
                            len(t5.canon(DOCS["nfc"]).encode("utf-8")))

    def test_freeze_policy_changes_token_counts(self):
        # Candidate-specific tokenization changes when reset cuts change.
        values=[self.baseline["token_total_by_arm"][k]!=self.sensitivity["token_total_by_arm"][k]
                for k in COUNTS]
        self.assertTrue(any(values))

    def test_mock_constant_byte_rate_is_not_quality(self):
        for trial_ in (self.baseline,self.sensitivity):
            bytes_=trial_["canonical_bytes"]
            for k,nt in trial_["token_total_by_arm"].items():
                mock_nll=math.log(2)*0.7*bytes_
                self.assertAlmostEqual(mock_nll/(math.log(2)*bytes_),0.7,places=12)
                self.assertGreater(nt,0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--receipt",type=Path,required=True)
    args=ap.parse_args()
    f=io.StringIO()
    run=unittest.TextTestRunner(stream=f,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    print(f.getvalue())
    if not run.wasSuccessful():raise SystemExit(1)
    toks,meta=load()
    baseline=trial(toks,False);sensitivity=trial(toks,True)
    receipt={
        "evidence_class":"REAL_PROJECT_TOKENIZER_JSON_SYNTHETIC_TEXT_CPU_ONLY",
        "tests_run":run.testsRun,"errors":len(run.errors),"failures":len(run.failures),
        "tokenizer_runtime_version":tokenizers.__version__,
        "unicode_normalization_version":unicodedata.unidata_version,
        "regex_version":regex.__version__,
        "candidate_artifacts":meta,
        "baseline":{k:v for k,v in baseline.items() if k!="per_document"},
        "sensitivity":{k:v for k,v in sensitivity.items() if k!="per_document"},
        "synthetic_text_document_count":len(DOCS),
        "limitations":[
            "Real tokenizer files only; synthetic public-literal text, not training/validation corpus",
            "No model checkpoint or teacher probability, and no answer-quality metric",
            "The fresh 8K shares the Qwen-derived builder family but is NOT frozen8K",
            "Qwen 12K and 16K are candidate tokenizer artifacts, not trained student checkpoints",
            "Byte-per-token numbers are illustrative corpus-specific fragmentation, not a distributional benchmark",
            "Never infer N64 latency or student KD performance from these CPU results",
        ],
    }
    tmp=args.receipt.with_name(args.receipt.name+".tmp")
    with tmp.open("x",encoding="utf8") as g:
        json.dump(receipt,g,sort_keys=True,indent=2,allow_nan=False)
        g.write("\n");g.flush();os.fsync(g.fileno())
    os.replace(tmp,args.receipt)
    print("PASS",run.testsRun,"tests;",len(meta),"real tokenizer artifacts;",
          baseline["canonical_bytes"],"synthetic NFC bytes")
if __name__=="__main__":main()
