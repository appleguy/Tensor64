#!/usr/bin/env python3
"""Fail-closed native 16K corpus binary/role/EOS tests; CPU, no torch dependency."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import ultra16k_native_sft_v1 as native


def fake_corpus(root:Path):
    root.mkdir()
    tokenizer=b"fixture-tokenizer-bytes"
    docs=[
        ([10,11,12,13,0],[0,0,0,1,1],[
            {"role":"user","start":0,"content_start":1,"end":2,"assistant_target_tokens":0},
            {"role":"assistant","start":2,"content_start":3,"end":4,"assistant_target_tokens":1}]),
        ([20,21,22,23,24,0],[0,0,0,1,1,1],[
            {"role":"user","start":0,"content_start":1,"end":2,"assistant_target_tokens":0},
            {"role":"assistant","start":2,"content_start":3,"end":5,"assistant_target_tokens":2}]),
    ]
    ids=[];mask=[];spans=[];cursor=0
    for i,(tokens,labels,details) in enumerate(docs):
        prefix=tokens[:details[-1]["content_start"]]
        spans.append({"id":str(i),"candidate_sha256":str(i),
           "source_group":"train-fam","fact_cluster":"fact",
           "source_ids":["src"],"role":"train",
           "start":cursor,"end":cursor+len(tokens),
           "supervised_tokens":sum(labels),
           "assistant_target_tokens":sum(labels),
           "role_segments":details,
           "final_answer_sha256":"sample",
           "inference_prefix_token_count":len(prefix),
           "inference_prefix_ids_sha256":native.sha_bytes(
               struct.pack("<"+"H"*len(prefix),*prefix))})
        cursor+=len(tokens); ids.extend(tokens);mask.extend(labels)
    data={
        native.TOKENS_FILE:struct.pack("<"+"H"*len(ids),*ids),
        native.MASK_FILE:bytes(mask),
        native.SPANS_FILE:("".join(json.dumps(s)+"\n" for s in spans)).encode(),
        native.TOK_FILE:tokenizer,
    }
    for name,body in data.items():
        (root/name).write_bytes(body)
    m={
        "schema":native.SCHEMA,"role":"train","source_split":"train",
        "vocab_size":16384,"tokenizer_sha256":native.sha_bytes(tokenizer),
        "eos_id":0,"pad_id":1,"training_ready":False,
        "external_eval_disjointness_certified":False,"locked_eval_used":False,
        "source_groups":["train-fam"],"records":2,
        "token_count":len(ids),"masked_supervised_tokens":sum(mask),
        "masked_prompt_tokens":len(mask)-sum(mask),
        "files":{name:{"bytes":len(body),"sha256":native.sha_bytes(body)}
                 for name,body in data.items()},
    }
    (root/native.RECEIPT).write_text(json.dumps(m)+"\n")
    return m


def reseal(root,manifest):
    for name in manifest["files"]:
        body=(root/name).read_bytes()
        manifest["files"][name]={"bytes":len(body),"sha256":native.sha_bytes(body)}
    (root/native.RECEIPT).write_text(json.dumps(manifest)+"\n")


class NativeCorpusValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"arm"
        self.manifest=fake_corpus(self.root)
        self.tok_sha=self.manifest["tokenizer_sha256"]

    def verify(self):
        return native.verify_native_root(self.root,expected_tokenizer_sha256=self.tok_sha)

    def test_valid_corpus_exact_eos_and_roles(self):
        r=self.verify()
        self.assertTrue(r["verified"])
        self.assertEqual(r["records"],2)
        self.assertEqual(r["assistant_loss_targets"],5)

    def test_corrupted_bytes_fail_sha(self):
        with (self.root/native.MASK_FILE).open("r+b") as out:
            out.seek(3);out.write(b"\x00")
        with self.assertRaisesRegex(ValueError,"native file hash"):
            self.verify()

    def test_resealed_user_role_leak_still_fails(self):
        body=bytearray((self.root/native.MASK_FILE).read_bytes())
        body[1]=1
        (self.root/native.MASK_FILE).write_bytes(body)
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"mask/role|mask disagree"):
            self.verify()

    def test_resealed_missing_eos_still_fails(self):
        raw=bytearray((self.root/native.TOKENS_FILE).read_bytes())
        raw[8:10]=struct.pack("<H",123)
        (self.root/native.TOKENS_FILE).write_bytes(raw)
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"EOS"):
            self.verify()

    def test_resealed_nonstrict_mask_still_fails(self):
        raw=bytearray((self.root/native.MASK_FILE).read_bytes())
        raw[3]=2
        (self.root/native.MASK_FILE).write_bytes(raw)
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"non-binary"):
            self.verify()

    def test_inference_prefix_tamper_fails_even_when_resealed(self):
        spans=[json.loads(x) for x in (self.root/native.SPANS_FILE).read_text().splitlines()]
        spans[0]["inference_prefix_ids_sha256"]="0"*64
        (self.root/native.SPANS_FILE).write_text("".join(json.dumps(x)+"\n" for x in spans))
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"generation prefix"):
            self.verify()

    def test_wrong_tokenizer_refuses(self):
        with self.assertRaisesRegex(ValueError,"tokenizer"):
            native.verify_native_root(self.root,expected_tokenizer_sha256="9"*64)

    def test_refuses_unclean_training_by_default(self):
        with self.assertRaises(PermissionError):
            native.Ultra16kTrainSampler(self.root)

    def test_resealed_unauthorized_training_status_fails(self):
        self.manifest["training_ready"]=True
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"approval"):
            self.verify()

    def test_document_span_boundary_gap_rejected(self):
        spans=[json.loads(x) for x in (self.root/native.SPANS_FILE).read_text().splitlines()]
        spans[1]["start"]=spans[1]["start"]+1
        (self.root/native.SPANS_FILE).write_text("".join(json.dumps(x)+"\n" for x in spans))
        reseal(self.root,self.manifest)
        with self.assertRaisesRegex(ValueError,"span boundary"):
            self.verify()

    def test_inference_prefix_requires_assistant(self):
        class MockTokenizer:
            def encode(self,text,add_special_tokens=False):
                return type("Enc",(),{"ids":[1,2]})()
        with self.assertRaisesRegex(ValueError,"assistant target"):
            native.generation_prefix_tokens([{"role":"user","content":"Hi"}],MockTokenizer())

    def test_no_path_symlink_to_unapproved_bytes(self):
        link=self.root/native.TOKENS_FILE
        new=self.root/"other"
        link.rename(new)
        try:
            link.symlink_to(new)
        except OSError:
            self.skipTest("symlink creation prohibited")
        with self.assertRaisesRegex(ValueError,"invalid native input"):
            self.verify()


if __name__=="__main__":
    unittest.main()
