#!/usr/bin/env python3
"""Task-local grapheme-safe fixed-byte-span audit, CPU synthetic-only.

Reads repo-tracked frozen 8K tokenizer only. Comparator tokenizers are tiny
synthetic BPE, NOT 12K/16K. No repo edits, private data, weights or hardware.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import unicodedata
import unittest
import regex
from tokenizers import Tokenizer

DIR=Path(__file__).resolve().parent
REPO=Path("/Volumes/NVM/AI Coding Projects/Tensor64")
FROZEN8=REPO/"experiments/t64_quality/tokenizer.json"
EXPECTED_8_SHA="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
sp=importlib.util.spec_from_file_location("t5",DIR/"turn-5.cross_vocab_scorer_draft.py")
t5=importlib.util.module_from_spec(sp);sp.loader.exec_module(t5)
CAP=192
FAMILY="👩‍👩‍👧‍👦"
KEYCAP="1️⃣"
FLAG="🇺🇸"
DOCS={
    "prose":"An English dialogue about a Nintendo 64 model. "*14,
    "family":"a"*178 + FAMILY + " says hello. "*15,
    "combining":"b"*190 + "e\u034F" + " plus composed café. "*16,
    "crlf":"c"*191 + "\r\n" + "next paragraph. "*16,
    "unicode":("Café "+FAMILY+" "+KEYCAP+" "+FLAG+" and pine 🌲. ")*20,
    "nfc":"e\u0301 and \u00e9 both become composed café after normalization. "*12,
}
BAD_CONTROL="literal <|endoftext|> as text"
LONG_CLUSTER="a"+"\u034f"*100

def sha(data): return hashlib.sha256(data).hexdigest()
def canon(s): return unicodedata.normalize("NFC",s)

def char_spans(text,cap):
    # The old turn-5 source algorithm. Intended control, *not* safe.
    return list(t5.spans(text,cap))

def grapheme_spans(text,cap):
    if cap < 4: raise ValueError("cap must allow a full Unicode scalar")
    s=canon(text)
    pos=0
    lo=0
    buf=[]
    result=[]
    for cluster in regex.findall(r"\X",s):
        part=cluster.encode("utf-8")
        if len(part)>cap:
            raise ValueError("oversize_grapheme_cluster")
        if buf and pos-lo+len(part)>cap:
            segment=b"".join(buf)
            assert pos-lo==len(segment)
            if canon(segment.decode("utf-8"))!=segment.decode("utf-8"):
                raise ValueError("NFC unstable span")
            result.append((lo,pos,segment))
            lo=pos
            buf=[]
        buf.append(part);pos+=len(part)
    if buf:
        segment=b"".join(buf)
        if canon(segment.decode("utf-8"))!=segment.decode("utf-8"):
            raise ValueError("NFC unstable final span")
        result.append((lo,pos,segment))
    if b"".join(b for _,_,b in result)!=s.encode("utf-8"):
        raise ValueError("grapheme splitter lost or duplicated bytes")
    return result

def is_grapheme_safe(text, windows):
    original=canon(text)
    endset=set()
    n=0
    for g in regex.findall(r"\X",original):
        n+=len(g.encode("utf-8"))
        endset.add(n)
    return all(end in endset for _,end,_ in windows)

def make_plan(texts,toks,cap=CAP):
    names=sorted(toks)
    windows=[]
    docs=[]
    for name,s in sorted(texts.items()):
        src=s.encode("utf-8")
        canonical=canon(s).encode("utf-8")
        segments=grapheme_spans(s,cap)
        if not segments: raise ValueError("empty text")
        docs.append({
            "document_key_sha256":sha(name.encode("utf-8")),
            "source_sha256":sha(src),
            "canonical_sha256":sha(canonical),
            "source_bytes":len(src),
            "canonical_bytes":len(canonical),
            "nfc_changed":src!=canonical,
            "span_count":len(segments),
        })
        for start,end,part in segments:
            by_arm={}
            for key in names:
                ids=t5.encode_span(toks[key],part,256)
                # Bound must be verified, not inferred for arbitrary tokenizers.
                if len(ids)>len(part):
                    raise AssertionError("byte complete tokenization exceeded bytes")
                by_arm[key]={"tokens":len(ids),
                             "target_sha256":t5.token_sha(ids)}
            windows.append({
                "document_key_sha256":sha(name.encode("utf-8")),
                "start":start,"end":end,"bytes":len(part),
                "span_sha256":sha(part),"arms":by_arm
            })
        if not is_grapheme_safe(s,segments):
            raise ValueError("not grapheme aligned")
        assert b"".join(b for _,_,b in segments)==canonical
    return {"policy":"T64_CROSS_VOCAB_UAX29_GRAPHEME_BYTE_CAP_DRAFT_v1",
            "cap_bytes":cap,"doc_count":len(docs),"span_count":len(windows),
            "tokenizer_name_to_vocab_size":{
                name:toks[name].get_vocab_size(with_added_tokens=True) for name in names},
            "documents":docs,"windows":windows}

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_raw=FROZEN8.read_bytes()
        cls.real=Tokenizer.from_file(str(FROZEN8))
        cls.toys=t5.build_toy_tokenizers()
        cls.toks={"real_frozen8k":cls.real,**cls.toys}
        cls.plan=make_plan(DOCS,cls.toks)

    def test_actual_8k_source_hash_and_special_ids(self):
        self.assertEqual(sha(self.real_raw),EXPECTED_8_SHA)
        self.assertEqual(self.real.get_vocab_size(with_added_tokens=True),8192)
        self.assertEqual((self.real.token_to_id("<|endoftext|>"),
                          self.real.token_to_id("<|pad|>")),(0,1))

    def test_every_canonical_byte_covered_once(self):
        for name,s in DOCS.items():
            segments=grapheme_spans(s,CAP)
            self.assertEqual(b"".join(x[2] for x in segments),canon(s).encode("utf-8"))
            self.assertEqual(segments[0][0],0)
            self.assertEqual(segments[-1][1],len(canon(s).encode("utf-8")))
            for a,b in zip(segments,segments[1:]):
                self.assertEqual(a[1],b[0])

    def test_grapheme_boundaries_all_safe(self):
        for s in DOCS.values():
            self.assertTrue(is_grapheme_safe(s,grapheme_spans(s,CAP)))

    def test_codepoint_naive_splits_a_family_emoji(self):
        self.assertFalse(is_grapheme_safe(DOCS["family"],char_spans(DOCS["family"],CAP)))
        self.assertTrue(is_grapheme_safe(DOCS["family"],grapheme_spans(DOCS["family"],CAP)))

    def test_codepoint_naive_splits_combiner_even_when_individual_span_nfc_stable(self):
        old=char_spans(DOCS["combining"],CAP)
        self.assertFalse(is_grapheme_safe(DOCS["combining"],old))
        self.assertTrue(all(canon(x.decode("utf-8"))==x.decode("utf-8") for _,_,x in old))
        self.assertTrue(is_grapheme_safe(DOCS["combining"],grapheme_spans(DOCS["combining"],CAP)))

    def test_codepoint_naive_splits_crlf(self):
        self.assertFalse(is_grapheme_safe(DOCS["crlf"],char_spans(DOCS["crlf"],CAP)))
        self.assertTrue(is_grapheme_safe(DOCS["crlf"],grapheme_spans(DOCS["crlf"],CAP)))

    def test_all_spans_fit_byte_cap_and_256_token_capacity(self):
        for w in self.plan["windows"]:
            self.assertLessEqual(w["bytes"],CAP)
            for arm in self.toks:
                self.assertLessEqual(w["arms"][arm]["tokens"],256)
                self.assertLessEqual(w["arms"][arm]["tokens"],w["bytes"])

    def test_grapheme_too_large_fails_closed_not_truncated(self):
        with self.assertRaisesRegex(ValueError,"oversize_grapheme_cluster"):
            grapheme_spans(LONG_CLUSTER,CAP)

    def test_unicode_surrogate_rejected(self):
        with self.assertRaises(UnicodeEncodeError):
            grapheme_spans("\ud800",CAP)

    def test_literal_control_string_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"special-token target"):
            make_plan({"control":BAD_CONTROL},{"real_frozen8k":self.real})

    def test_nfc_denominator_distinct_from_source(self):
        docs={d["source_sha256"]:d for d in self.plan["documents"]}
        self.assertEqual(len(docs),len(DOCS))
        self.assertTrue(any(d["nfc_changed"] for d in docs.values()))

    def test_mock_path_bpb_same_canonical_bytes(self):
        # Different tokenization counts, same manually assigned fake bits/byte.
        sums={k:0. for k in self.toks}
        denom=sum(d["canonical_bytes"] for d in self.plan["documents"])
        for w in self.plan["windows"]:
            for arm in self.toks:
                n=w["arms"][arm]["tokens"]
                self.assertGreater(n,0)
                sums[arm]+=(0.7*w["bytes"]*0.6931471805599453/n)*n
        for arm in self.toks:
            self.assertAlmostEqual(sums[arm]/(.6931471805599453*denom),.7,places=12)

    def test_byte_cap_not_sufficient_without_tokenizer_roundtrip(self):
        class Broken:
            def encode(self,*args,**kwargs):
                class E: ids=[1]
                return E()
            def get_added_tokens_decoder(self):return {}
            def decode(self,*args,**kwargs):return "wrong"
        with self.assertRaisesRegex(ValueError,"changed the canonical"):
            t5.encode_span(Broken(),b"hello",256)

    def test_empty_document_fails(self):
        with self.assertRaisesRegex(ValueError,"empty text"):
            make_plan({"empty":""},{"real_frozen8k":self.real})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--receipt",type=Path,required=True)
    args=p.parse_args()
    f=io.StringIO()
    run=unittest.TextTestRunner(stream=f,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    print(f.getvalue())
    if not run.wasSuccessful():raise SystemExit(1)
    toks={"real_frozen8k":Tokenizer.from_file(str(FROZEN8)),**t5.build_toy_tokenizers()}
    plan=make_plan(DOCS,toks)
    old_breaks={k: not is_grapheme_safe(v,char_spans(v,CAP)) for k,v in DOCS.items()}
    receipt={
        "evidence_class":"TRACKED_FROZEN8K_PLUS_SYNTHETIC_TEXT_CPU_ONLY",
        "tests":run.testsRun,"failures":len(run.failures),"errors":len(run.errors),
        "frozen8k_on_disk_sha256":sha(FROZEN8.read_bytes()),
        "cap_bytes":CAP,"context_cap_tokens":256,
        "unicode_version":unicodedata.unidata_version,
        "regex_version":regex.__version__,
        "policy":plan["policy"],
        "documents":len(DOCS),"spans":plan["span_count"],
        "source_bytes":sum(d["source_bytes"] for d in plan["documents"]),
        "canonical_bytes":sum(d["canonical_bytes"] for d in plan["documents"]),
        "candidate_tokenizers":plan["tokenizer_name_to_vocab_size"],
        "old_codepoint_split_grapheme_violations":old_breaks,
        "new_grapheme_split_violations":0,
        "limitations":[
           "192-byte cap is a draft diagnostic, not a production context decision",
           "Grapheme boundaries still split words/sentences and may change model quality",
           "Only one real tracked 8K; other arms are tiny toy vocabularies",
           "Byte-level bound depends on all tokens decoding to nonempty bytes without hidden insertions",
           "No teacher, checkpoint, training, N64, private corpus or GPU accessed",
        ]}
    tmp=args.receipt.with_suffix(args.receipt.suffix+".tmp")
    with tmp.open("x",encoding="utf-8") as g:
        json.dump(receipt,g,sort_keys=True,indent=2)
        g.write("\n");g.flush();os.fsync(g.fileno())
    os.replace(tmp,args.receipt)
    print("PASS",run.testsRun,"tests; naive grapheme failures",
          sum(old_breaks.values()),"of",len(old_breaks),"real byte-cap 192")
if __name__=="__main__":
    main()
