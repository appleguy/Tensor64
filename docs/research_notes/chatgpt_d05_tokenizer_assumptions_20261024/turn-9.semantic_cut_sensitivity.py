#!/usr/bin/env python3
"""Task-local, synthetic-only semantic-cut-vs-greedy grapheme scoring audit.

Only reads a tracked public frozen8k tokenizer; no private corpora/models.
Sentence detection is a deliberately simple predeclared HEURISTIC, not NLP.
"""
from __future__ import annotations
import argparse
from collections import Counter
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

HERE=Path(__file__).resolve().parent
r8=HERE/"turn-8.grapheme_span_proof.py"
spec=importlib.util.spec_from_file_location("turn8",r8)
t8=importlib.util.module_from_spec(spec);spec.loader.exec_module(t8)
t5=t8.t5
CAP=192
LOOKBACK=48
ROOT=Path("/Volumes/NVM/AI Coding Projects/Tensor64")
FROZEN=ROOT/"experiments/t64_quality/tokenizer.json"
EXPECTED="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
POLICY="T64_CROSS_VOCAB_UAX29_SEMANTIC_LOOKBACK_DRAFT_v1"
# All synthetic example sentences and emoji sequences, no private material.
DOCS=dict(t8.DOCS)
DOCS.update({
    "lively":("I like this little machine. Do you? Yes! It can talk to you.\n"
              "It remembers yesterday, but not forever. ")*18,
    "word":("H"+"e"*190+"llo world. A sentence ends here! ")*6,
    "decimals":("For example 3.14 is pi; 2.718 is e. Then it ends. ")*24,
    "bullets":("First question? Yes.\nSecond question! Maybe.\r\nThird thought. ")*20,
    "words_only":("tree river stone little stories sunshine kindness wonder ")*24,
})

def digest(b):return hashlib.sha256(b).hexdigest()
def is_sentence(text, upto_char_idx, next_char_idx):
    # Only boundary that ends in terminal punctuation and is followed by
    # Unicode whitespace; abbreviations and decimals remain heuristics.
    prev=text[:upto_char_idx]
    tail=prev.rstrip()
    if not tail or tail[-1] not in ".!?":
        return False
    nxt=text[next_char_idx:next_char_idx+1]
    return not nxt or nxt.isspace()

def graphemes(s):
    text=t5.canon(s)
    clusters=[]
    p=0
    end_byte=0
    for match in regex.finditer(r"\X",text):
        raw=match.group().encode("utf-8")
        end_byte+=len(raw)
        clusters.append({
            "text":match.group(),"start_char":match.start(),"end_char":match.end(),
            "start_byte":end_byte-len(raw),"end_byte":end_byte,"raw":raw
        })
    assert b"".join(x["raw"] for x in clusters)==text.encode("utf-8")
    return text,clusters

def choose_cut(text, clusters, start, furthest, *, lookback=LOOKBACK):
    end=clusters[furthest-1]["end_byte"]
    floor=max(clusters[start]["start_byte"]+1,end-lookback)
    choices=[]
    for j in range(start+1,furthest+1):
        c=clusters[j-1]
        if c["end_byte"] < floor:continue
        if "\n" in c["text"] or "\r" in c["text"]:
            tag="newline"; rank=0
        elif is_sentence(text,c["end_char"],clusters[j]["start_char"] if j<len(clusters) else len(text)):
            tag="sentence_heuristic";rank=1
        elif c["text"][-1:].isspace():
            tag="whitespace";rank=2
        else:continue
        choices.append((rank,-c["end_byte"],j,tag))
    if not choices:return furthest,"grapheme_cap_fallback"
    _,_,chosen,tag=min(choices)
    return chosen,tag

def semantic_spans(source,cap=CAP,lookback=LOOKBACK):
    if cap<4 or lookback<0 or lookback>=cap:
        raise ValueError("invalid cap/lookback")
    text,clusters=graphemes(source)
    if not clusters: raise ValueError("empty text")
    out=[]
    start=0
    while start<len(clusters):
        first=clusters[start]["start_byte"]
        furthest=start
        while furthest<len(clusters):
            x=clusters[furthest]
            if x["end_byte"]-x["start_byte"]>cap:
                raise ValueError("oversize_grapheme_cluster")
            if x["end_byte"]-first>cap: break
            furthest+=1
        if furthest==start: raise ValueError("no legal grapheme in byte cap")
        # Do not alter an already-terminal document cut.
        if furthest==len(clusters):
            j,tag=furthest,"document_end"
        else:
            j,tag=choose_cut(text,clusters,start,furthest,lookback=lookback)
        if j<=start or j>furthest:raise ValueError("nonprogress cut")
        end=clusters[j-1]["end_byte"]
        bs=text.encode("utf-8")[first:end]
        if len(bs)>cap or not bs or bs !=b"".join(x["raw"] for x in clusters[start:j]):
            raise ValueError("invalid bytes")
        if t5.canon(bs.decode("utf-8"))!=bs.decode("utf-8"):
            raise ValueError("span failed NFC stability")
        out.append((first,end,bs,tag))
        start=j
    if b"".join(x[2] for x in out)!=text.encode("utf-8"):
        raise ValueError("loss of input bytes")
    return out

def cut_midword(text, spans):
    s=t5.canon(text).encode("utf-8")
    return sum(1 for _,end,*_ in spans[:-1] if end and end<len(s)
               and chr(s[end-1]).isascii() and chr(s[end]).isascii()
               and chr(s[end-1]).isalnum() and chr(s[end]).isalnum())

def assess_docs(docs,toks,semantic=True):
    results={}
    for key,text in sorted(docs.items()):
        if semantic:
            spans=semantic_spans(text)
        else:
            spans=[(a,z,v,"grapheme_cap_fallback") for a,z,v in t8.grapheme_spans(text,CAP)]
        values=[]
        for a,end,bs,tag in spans:
            row={"start":a,"end":end,"bytes":len(bs),"tag":tag,
                 "sha256":digest(bs),"tok_counts":{}}
            for name,tok in toks.items():
                ids=t5.encode_span(tok,bs,256)
                row["tok_counts"][name]=len(ids)
                if len(ids)>len(bs):
                    raise ValueError("token output count exceeds decoded byte count")
            values.append(row)
        results[key]={
            "source_sha256":digest(text.encode("utf-8")),
            "canonical_sha256":digest(t5.canon(text).encode("utf-8")),
            "source_bytes":len(text.encode("utf-8")),
            "canonical_bytes":len(t5.canon(text).encode("utf-8")),
            "span_count":len(spans),"midword_cuts_ascii":cut_midword(text,spans),
            "cuts_by_tag":dict(Counter(x["tag"] for x in values)),
            "span_lengths": [x["bytes"] for x in values],
            "tok_counts":{name:sum(v["tok_counts"][name] for v in values) for name in toks},
            "coverage_digest":digest(b"".join(x[2] for x in spans)),
        }
    return results

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real=Tokenizer.from_file(str(FROZEN))
        cls.toks={"frozen8k":cls.real,**t5.build_toy_tokenizers()}
        cls.natural=assess_docs(DOCS,cls.toks,semantic=True)
        cls.greedy=assess_docs(DOCS,cls.toks,semantic=False)

    def test_frozen8k_source_is_pinned(self):
        self.assertEqual(digest(FROZEN.read_bytes()),EXPECTED)
        self.assertEqual(self.real.get_vocab_size(with_added_tokens=True),8192)

    def test_identical_original_and_normalized_bytes(self):
        for name in DOCS:
            a,b=self.natural[name],self.greedy[name]
            self.assertEqual(a["canonical_sha256"],b["canonical_sha256"])
            self.assertEqual(a["source_sha256"],b["source_sha256"])
            self.assertEqual(a["canonical_bytes"],b["canonical_bytes"])

    def test_reconstruct_entire_canonical_stream(self):
        for name,text in DOCS.items():
            s=t5.canon(text).encode("utf-8")
            spans=semantic_spans(text)
            self.assertEqual(b"".join(x[2] for x in spans),s)
            self.assertEqual(spans[0][0],0)
            self.assertEqual(spans[-1][1],len(s))
            for left,right in zip(spans,spans[1:]):
                self.assertEqual(left[1],right[0])

    def test_graphemes_not_split(self):
        for s in DOCS.values():
            self.assertTrue(t8.is_grapheme_safe(s,[(a,b,c) for a,b,c,_ in semantic_spans(s)]))

    def test_caps_and_candidate_token_roundtrip(self):
        for text in DOCS.values():
            for _,_,part,_ in semantic_spans(text):
                self.assertLessEqual(len(part),CAP)
                for t in self.toks.values():
                    self.assertLessEqual(len(t5.encode_span(t,part,256)),256)

    def test_prefers_predeclared_word_boundary_for_prose(self):
        self.assertGreater(self.natural["words_only"]["cuts_by_tag"].get("whitespace",0),0)
        self.assertLessEqual(self.natural["prose"]["midword_cuts_ascii"],
                             self.greedy["prose"]["midword_cuts_ascii"])

    def test_sentence_cut_detected(self):
        self.assertGreater(self.natural["lively"]["cuts_by_tag"].get("sentence_heuristic",0),0)

    def test_newline_cut_detected(self):
        self.assertGreater(self.natural["bullets"]["cuts_by_tag"].get("newline",0),0)

    def test_decimal_not_sentence_without_whitespace(self):
        s="x"*175+" 3.14159 "+(" more words. "*10)
        a=semantic_spans(s)
        for _,end,_,tag in a:
            if tag=="sentence_heuristic":
                self.assertNotEqual(t5.canon(s).encode("utf-8")[max(0,end-2):end+2],b"3.14")

    def test_oversize_grapheme_rejected(self):
        with self.assertRaisesRegex(ValueError,"oversize_grapheme"):
            semantic_spans(t8.LONG_CLUSTER)

    def test_empty_text_rejected(self):
        with self.assertRaisesRegex(ValueError,"empty"):
            semantic_spans("")

    def test_invalid_limits_rejected(self):
        for cap,lb in ((0,0),(192,192),(3,1),(48,-1)):
            with self.assertRaisesRegex(ValueError,"invalid cap"):
                semantic_spans("text",cap,lb)

    def test_literal_special_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"special-token target"):
            assess_docs({"control":t8.BAD_CONTROL},{"frozen8k":self.real})

    def test_different_policies_not_same_manifest(self):
        # Primary invariant: cannot pretend the reset partition is the same
        # when semantics policy chooses a different cut.
        self.assertNotEqual(self.natural["prose"]["span_lengths"],
                            self.greedy["prose"]["span_lengths"])

    def test_policy_does_not_select_per_candidate_windows(self):
        whole=semantic_spans(DOCS["lively"])
        expected=[(a,b) for a,b,_,_ in whole]
        for tok in self.toks.values():
            got=[(a,b) for a,b,part,_ in whole if t5.encode_span(tok,part,256)]
            self.assertEqual(got,expected)

    def test_not_assume_reset_count_improved(self):
        a=sum(x["span_count"] for x in self.natural.values())
        b=sum(x["span_count"] for x in self.greedy.values())
        self.assertGreaterEqual(a,b)

    def test_synthetic_reset_penalty_changes_bpb(self):
        # Synthetic thought experiment, NOT observed model NLL.
        # Both policies see identical bytes. A hypothetical 12-nat
        # per-independent-window startup penalty changes aggregate BPB.
        import math
        bytes_=sum(x["canonical_bytes"] for x in self.natural.values())
        n_sem=sum(x["span_count"] for x in self.natural.values())
        n_greedy=sum(x["span_count"] for x in self.greedy.values())
        observed=(n_sem-n_greedy)*12/(math.log(2)*bytes_)
        self.assertAlmostEqual(observed, 24/(math.log(2)*bytes_),places=12)
        self.assertGreater(observed, .003)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--receipt",type=Path,required=True)
    args=ap.parse_args()
    stream=io.StringIO()
    res=unittest.TextTestRunner(stream=stream,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    print(stream.getvalue())
    if not res.wasSuccessful():raise SystemExit(1)
    toks={"frozen8k":Tokenizer.from_file(str(FROZEN)),**t5.build_toy_tokenizers()}
    old=assess_docs(DOCS,toks,semantic=False)
    new=assess_docs(DOCS,toks,semantic=True)
    summary={}
    for k in ("source_bytes","canonical_bytes","span_count","midword_cuts_ascii"):
        summary[k]={"greedy":sum(x[k] for x in old.values()),"semantic":sum(x[k] for x in new.values())}
    import math
    # Hypothetical startup cost, not an observed model loss.
    summary["synthetic_12_nat_per_reset_policy_delta_bpb"] = (
        (summary["span_count"]["semantic"]-summary["span_count"]["greedy"])*12/
        (math.log(2)*summary["canonical_bytes"]["semantic"]))
    summary["semantic_cuts_by_tag"]=dict(Counter({
        t:sum(row["cuts_by_tag"].get(t,0) for row in new.values())
        for t in set(t for row in new.values() for t in row["cuts_by_tag"])
    }))
    receipt={
        "evidence_class":"TRACKED_8K_PLUS_SYNTHETIC_CORPUS_CPU_ONLY",
        "tests_run":res.testsRun,"errors":len(res.errors),"failures":len(res.failures),
        "policy":POLICY,"cap_bytes":CAP,"lookback_bytes":LOOKBACK,
        "unicode_version":unicodedata.unidata_version,"regex_version":regex.__version__,
        "tracked8k_on_disk_sha256":digest(FROZEN.read_bytes()),
        "candidate_vocab_sizes":{k:v.get_vocab_size(with_added_tokens=True) for k,v in toks.items()},
        "docs":len(DOCS),"summary":summary,
        "per_document":{k:{
            "greedy_spans":old[k]["span_count"],"semantic_spans":new[k]["span_count"],
            "greedy_midword_cuts":old[k]["midword_cuts_ascii"],
            "semantic_midword_cuts":new[k]["midword_cuts_ascii"],
        } for k in DOCS},
        "limitations":[
            "Whitespace and terminal punctuation boundaries are heuristic, not linguistic gold",
            "All source text fabricated to stress the policies; aggregate not population estimate",
            "Only real candidate is frozen8K; others are 270/300/360 synthetic BPE",
            "No teacher/model NLL, no quality metric, no GPU, no N64",
            "Changing reset policy changes the BPB estimand; comparisons across policies are sensitivity only",
        ],
    }
    temp=args.receipt.with_name(args.receipt.name+".tmp")
    with temp.open("x",encoding="utf8") as f:
        json.dump(receipt,f,indent=2,sort_keys=True)
        f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,args.receipt)
    print("PASS",res.testsRun,"semantic-break tests",
          "midword",summary["midword_cuts_ascii"],
          "windows",summary["span_count"])
if __name__=="__main__":main()
