#!/usr/bin/env python3
"""DRAFT cross-vocab canonical-byte-span scorer, synthetic CPU fixtures only.

Does not load model weights, touch private data or write to the Tensor64 repo.
Toy tokenizers are trained only on literal synthetic text below, in memory.
No actual model scoring: receipt NLLs are deterministic mock numbers.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import unicodedata
import unittest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

POLICY = "T64_CROSS_VOCAB_NFC_FIXED_BYTE_SPAN_BOS0_EOS_UNSCORED_DRAFT_v1"
BOS, PAD = "<|endoftext|>", "<|pad|>"
SAMPLE_TEXT = [
    "The little machine says hello. This is an English language example. " * 4,
    "Plans, questions, and answers. Can't we evaluate fairly? Yes, let's test.\n" * 5,
    "Café, jalapeño, naïve. The emoji 🌲 is four bytes, and π is two. " * 6,
    "Numbers 0123456789, punctuation !?..., and  repeated  whitespace.\n" * 6,
]

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def canon(source: str) -> str:
    return unicodedata.normalize("NFC", source)

def build_toy_tokenizers():
    out = {}
    for name, size in (("toy_small", 270), ("toy_mid", 300), ("toy_large", 360)):
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(
            SAMPLE_TEXT, trainers.BpeTrainer(vocab_size=size,
                special_tokens=[BOS, PAD],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False))
        assert tokenizer.token_to_id(BOS) == 0
        assert tokenizer.token_to_id(PAD) == 1
        out[name] = tokenizer
    return out

def spans(source: str, max_utf8_bytes: int):
    """Maximal contiguous UTF-8-aligned spans, selected without a tokenizer."""
    if max_utf8_bytes < 4:
        raise ValueError("max_utf8_bytes must accommodate any UTF-8 scalar")
    text = canon(source)
    start = end = 0
    for char in text:
        size = len(char.encode("utf-8"))
        if end > start and end - start + size > max_utf8_bytes:
            yield start, end, text.encode("utf-8")[start:end]
            start = end
        end += size
    if end > start:
        yield start, end, text.encode("utf-8")[start:end]

def token_sha(token_ids):
    if not all(type(i) is int and 0 <= i <= 65535 for i in token_ids):
        raise ValueError("token out of uint16 bounds")
    return sha(struct.pack("<" + str(len(token_ids)) + "H", *token_ids))

def encode_span(tok, bs, max_target_tokens):
    if not bs:
        raise ValueError("empty span")
    try:
        text = bs.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise ValueError("split inside UTF-8 scalar") from exc
    if canon(text) != text:
        raise ValueError("span changes under NFC; boundary changes canonical text")
    enc = tok.encode(text, add_special_tokens=False)
    ids = [int(i) for i in enc.ids]
    specials = set(tok.get_added_tokens_decoder())
    if not ids or any(i in specials for i in ids):
        raise ValueError("empty or special-token target, including literal EOS alias")
    if len(ids) > max_target_tokens:
        raise ValueError("token overflow: reject complete common-span plan")
    if tok.decode(ids, skip_special_tokens=False).encode("utf-8") != bs:
        raise ValueError("tokenizer changed the canonical byte stream")
    return ids

def build_plan(sources: dict[str, str], toks: dict[str, Tokenizer],
               max_utf8_bytes=48, max_target_tokens=256):
    if not sources or not toks:
        raise ValueError("need source docs and tokenizers")
    if max_target_tokens < 1:
        raise ValueError("invalid token cap")
    token_hashes = {name:sha(tok.to_str().encode("utf-8")) for name,tok in toks.items()}
    if len(set(token_hashes.values())) != len(toks):
        raise ValueError("distinct candidate names refer to identical tokenizer JSON")
    docs, windows = [], []
    for doc_id, source in sorted(sources.items()):
        raw = source.encode("utf-8")
        canonical = canon(source).encode("utf-8")
        if not raw or not canonical:
            raise ValueError("empty source")
        if canonical.decode("utf-8") != canon(source):
            raise ValueError("Unicode canonicalization error")
        doc_id_hash = sha(doc_id.encode("utf-8"))
        doc = {"document_id_sha256":doc_id_hash,
               "source_sha256":sha(raw),
               "canonical_sha256":sha(canonical),
               "source_bytes":len(raw),
               "canonical_bytes":len(canonical),
               "nfc_changed":raw != canonical}
        docs.append(doc)
        for start,end,bs in spans(source,max_utf8_bytes):
            if canonical[start:end] != bs:
                raise ValueError("not a canonical byte span")
            ids_by_arm = {}
            for name, tok in toks.items():
                ids = encode_span(tok,bs,max_target_tokens)
                ids_by_arm[name] = {
                    "token_count":len(ids),
                    "target_id_sha256":token_sha(ids),
                    "input_id_sha256":token_sha([0]+ids[:-1]),
                }
            windows.append({"document_id_sha256":doc_id_hash,
                            "start_byte":start,"end_byte":end,
                            "span_bytes":len(bs),"span_sha256":sha(bs),
                            "arm_targets":ids_by_arm})
    for doc in docs:
        selected=sorted([w for w in windows if w["document_id_sha256"]==
                         doc["document_id_sha256"]],key=lambda w:w["start_byte"])
        at=0
        for w in selected:
            if w["start_byte"] != at or w["span_bytes"] != w["end_byte"]-at:
                raise ValueError("missing or overlapping bytes")
            at=w["end_byte"]
        if at != doc["canonical_bytes"]:
            raise ValueError("incomplete canonical byte coverage")
    return {"policy":POLICY, "evidence":"SYNTHETIC_CPU_ONLY",
            "candidate_names":sorted(toks), "tokenizer_sha256":token_hashes,
            "max_utf8_bytes":max_utf8_bytes,
            "max_target_tokens":max_target_tokens,
            "bos_id":0, "pad_id":1, "eos_scored":False,
            "reset_policy":"independent canonical UTF8 span, reset each span",
            "normalization":"NFC applied once before splitting all candidates",
            "original_byte_policy":"source separately hashed; denominator canonical bytes",
            "documents":docs, "windows":windows}

def mock_scores(plan, bits_per_byte=.7, seed=1996):
    """Mock constant rate per canonical byte. NOT a checkpoint or inference."""
    result={}
    for arm in plan["candidate_names"]:
        rows=[]
        for w in plan["windows"]:
            ids=w["arm_targets"][arm]
            # For a mathematical invariant test only: total span NLL exactly
            # ln(2) * bits_per_byte * span_bytes, independent of segmentation.
            n=ids["token_count"]
            vals=[math.log(2)*bits_per_byte*w["span_bytes"]/n]*n
            rows.append({"arm":arm,"seed":seed,
                         "document_id_sha256":w["document_id_sha256"],
                         "start_byte":w["start_byte"],"end_byte":w["end_byte"],
                         "span_sha256":w["span_sha256"],
                         "target_id_sha256":ids["target_id_sha256"],
                         "input_id_sha256":ids["input_id_sha256"],
                         "tokenizer_sha256":plan["tokenizer_sha256"][arm],
                         "policy":plan["policy"],"target_nll_nats":vals})
        result[arm]=rows
    return result

def check_scores(plan, by_arm, *, seed=1996):
    want=set(plan["candidate_names"])
    if set(by_arm) != want:
        raise ValueError("missing or extra candidate arm")
    expected={(w["document_id_sha256"],w["start_byte"],w["end_byte"]):w
              for w in plan["windows"]}
    if len(expected) != len(plan["windows"]):
        raise ValueError("duplicate plan span")
    total_bytes=sum(d["canonical_bytes"] for d in plan["documents"])
    if total_bytes != sum(w["span_bytes"] for w in plan["windows"]):
        raise ValueError("incomplete plan bytes")
    scores={}
    for arm, rows in by_arm.items():
        seen=set()
        sums={}
        for row in rows:
            key=(row["document_id_sha256"],row["start_byte"],row["end_byte"])
            if key not in expected or key in seen:
                raise ValueError("unexpected or duplicate window")
            seen.add(key)
            w=expected[key]
            ids=w["arm_targets"][arm]
            invariant={"arm":arm,"seed":seed,"span_sha256":w["span_sha256"],
                       "target_id_sha256":ids["target_id_sha256"],
                       "input_id_sha256":ids["input_id_sha256"],
                       "tokenizer_sha256":plan["tokenizer_sha256"][arm],
                       "policy":plan["policy"]}
            for field,value in invariant.items():
                if row.get(field) != value:
                    raise ValueError(field+" mismatch")
            vals=row.get("target_nll_nats")
            if type(vals) is not list or len(vals) != ids["token_count"]:
                raise ValueError("missing target or wrong count")
            if not all(type(v) in (int,float) and
                       math.isfinite(v) and v >= 0 for v in vals):
                raise ValueError("invalid loss")
            sums[key[0]]=sums.get(key[0],0)+math.fsum(vals)
        if seen != set(expected):
            raise ValueError("missing scored window")
        doc_map={d["document_id_sha256"]:d for d in plan["documents"]}
        if set(sums)!=set(doc_map):
            raise ValueError("missing scored document")
        doc_bpb={k:v/(math.log(2)*doc_map[k]["canonical_bytes"])
                 for k,v in sums.items()}
        total_nll=math.fsum(sums.values())
        scores[arm]={"total_target_nll_nats":total_nll,
                     "canonical_bytes":total_bytes,
                     "aggregate_canonical_path_bpb":total_nll/(math.log(2)*total_bytes),
                     "document_bpb":doc_bpb,
                     "windows_scored":len(seen)}
    return scores

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toks=build_toy_tokenizers()
        cls.sources={
            "doc1":"Café is nice. The tree 🌲 is also nice. "+SAMPLE_TEXT[0],
            "doc2":"Simple facts. "+"One two three. "*30,
            "doc3":"e\u0301 and \u00e9 normalize together. "+SAMPLE_TEXT[1],
        }
        cls.plan=build_plan(cls.sources,cls.toks,max_utf8_bytes=48)
        cls.score_rows=mock_scores(cls.plan)

    def test_many_different_vocabularies(self):
        counts={name:tok.get_vocab_size() for name,tok in self.toks.items()}
        self.assertEqual(len(set(counts.values())),3)
        self.assertEqual(self.plan["bos_id"],0)
        self.assertFalse(self.plan["eos_scored"])

    def test_utf8_and_byte_coverage(self):
        for doc in self.plan["documents"]:
            ws=sorted([w for w in self.plan["windows"] if
                       w["document_id_sha256"]==doc["document_id_sha256"]],
                      key=lambda r:r["start_byte"])
            self.assertEqual(ws[0]["start_byte"],0)
            self.assertEqual(ws[-1]["end_byte"],doc["canonical_bytes"])
            for left,right in zip(ws,ws[1:]):
                self.assertEqual(left["end_byte"],right["start_byte"])
                self.assertLessEqual(left["span_bytes"],48)
                for arm in self.plan["candidate_names"]:
                    self.assertLessEqual(right["arm_targets"][arm]["token_count"],256)

    def test_nfc_divergence_recorded(self):
        self.assertTrue(any(doc["nfc_changed"] for doc in self.plan["documents"]))
        self.assertTrue(any(doc["source_sha256"] != doc["canonical_sha256"]
                            for doc in self.plan["documents"]))

    def test_mock_equal_byte_normalized_bpb(self):
        scores=check_scores(self.plan,self.score_rows)
        for arm,record in scores.items():
            self.assertAlmostEqual(record["aggregate_canonical_path_bpb"],.7,places=12)
            self.assertEqual(record["windows_scored"],len(self.plan["windows"]))
            for value in record["document_bpb"].values():
                self.assertAlmostEqual(value,.7,places=12)

    def test_reject_duplicate(self):
        x=copy.deepcopy(self.score_rows)
        a=self.plan["candidate_names"][0]
        x[a].append(copy.deepcopy(x[a][0]))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            check_scores(self.plan,x)

    def test_reject_missing_window(self):
        x=copy.deepcopy(self.score_rows)
        x[self.plan["candidate_names"][0]].pop()
        with self.assertRaisesRegex(ValueError,"missing"):
            check_scores(self.plan,x)

    def test_reject_mutated_tokenizer_or_ids(self):
        for field in ("tokenizer_sha256","target_id_sha256","input_id_sha256"):
            x=copy.deepcopy(self.score_rows)
            x[self.plan["candidate_names"][0]][0][field]="0"*64
            with self.assertRaisesRegex(ValueError,field):
                check_scores(self.plan,x)

    def test_reject_negative_or_nan_nll(self):
        for val in (-.01,float("nan")):
            x=copy.deepcopy(self.score_rows)
            x[self.plan["candidate_names"][0]][0]["target_nll_nats"][0]=val
            with self.assertRaisesRegex(ValueError,"invalid loss"):
                check_scores(self.plan,x)

    def test_overflow_rejects_entire_common_plan(self):
        with self.assertRaisesRegex(ValueError,"token overflow"):
            build_plan(self.sources,self.toks,max_utf8_bytes=48,
                       max_target_tokens=1)

    def test_invalid_utf8_boundary_rejected(self):
        tk=self.toks["toy_small"]
        with self.assertRaisesRegex(ValueError,"UTF-8 scalar"):
            encode_span(tk,b"\xc3",256)

    def test_literal_eos_alias_must_not_be_target(self):
        tk=self.toks["toy_small"]
        with self.assertRaisesRegex(ValueError,"special-token target"):
            encode_span(tk,b"<|endoftext|>",256)

def main():
    import io
    ap=argparse.ArgumentParser()
    ap.add_argument("--receipt",type=Path,required=True)
    args=ap.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    buffer=io.StringIO()
    res=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    print(buffer.getvalue())
    if not res.wasSuccessful():
        raise SystemExit(1)
    p=Tests.plan
    out={
        "evidence_class":"SYNTHETIC_CPU_ONLY",
        "policy":POLICY,
        "tests_run":res.testsRun,"failures":len(res.failures),"errors":len(res.errors),
        "toy_vocab_sizes":{name:tok.get_vocab_size() for name,tok in Tests.toks.items()},
        "span_count":len(p["windows"]),
        "document_count":len(p["documents"]),
        "source_total_bytes":sum(r["source_bytes"] for r in p["documents"]),
        "canonical_total_bytes":sum(r["canonical_bytes"] for r in p["documents"]),
        "nfc_changed_docs":sum(r["nfc_changed"] for r in p["documents"]),
        "mock_bpb_by_arm":{
            arm:row["aggregate_canonical_path_bpb"]
            for arm,row in check_scores(p,Tests.score_rows).items()},
        "limitations":[
            "Toy vocabularies, not actual 8K/12K/16K artifacts.",
            "Mock per-target losses, not model-forward scores.",
            "NFC and EOS literal handling require production policy approval.",
            "No transformer context, Engram, Q16 checkpoint or teacher inference.",
            "This is a DRAFT new scoring policy, not adopted over Q16.",
        ],
    }
    temp=args.receipt.with_name(args.receipt.name+".tmp")
    temp.write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    os.replace(temp,args.receipt)
    print("PASS",res.testsRun,"SYNTHETIC CROSS-VOCAB SCORER TESTS")
if __name__=="__main__":
    main()
