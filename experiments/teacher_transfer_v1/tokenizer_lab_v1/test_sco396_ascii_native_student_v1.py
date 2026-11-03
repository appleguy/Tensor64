#!/usr/bin/env python3
"""Synthetic ASCII student-native control/vocab/direct decoder regression tests."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import unittest

from sco396_ascii_native_student_v1 import (
    ASCII_BYTES,BASE_COUNT,IDS,LEARNED_COUNT,ROLE_IDS,SPECIALS,SURFACES,
    WIDTH,bytelevel_inverse,bytepiece_table,content_ids,decode_visible,
    encode_dialogue,read_decoder_be,require_ascii,write_decoder_be,
)

class TinyFakeStudent:
    class Enc:
        def __init__(self,ids):self.ids=ids
    def encode(self,text,add_special_tokens=False):
        return self.Enc([9+ord(ch) for ch in text])

def synth_full_vocab():
    inverse=bytelevel_inverse()
    char={b:c for c,b in inverse.items()}
    vocab={SURFACES[name]:i for name,i in IDS.items()}
    nextid=len(IDS)
    for byte in sorted(ASCII_BYTES):
        vocab[char[byte]]=nextid
        nextid+=1
    # Synthetic distinct English/ASCII pieces, no Unicode fallback rows.
    for i in range(WIDTH-nextid):
        s="a"+format(i,"x")
        text="".join(char[ord(c)] for c in s)
        if text in vocab:raise AssertionError("synthetic collision")
        vocab[text]=nextid+i
    if len(vocab)!=WIDTH:raise AssertionError("synthetic exact width")
    return {"model":{"type":"BPE","vocab":vocab},"added_tokens":[
        {"id":i,"content":SURFACES[name],"special":True}
        for name,i in IDS.items()]}

class ASCIIStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc=synth_full_vocab()
        cls.raw,cls.base=bytepiece_table(cls.doc)
    def test_hard_16k_partition(self):
        self.assertEqual(WIDTH,16384)
        self.assertEqual(BASE_COUNT,98)
        self.assertEqual(len(SPECIALS),9)
        self.assertEqual(LEARNED_COUNT,16277)
        self.assertEqual(len(self.raw),WIDTH)
        self.assertEqual(set(self.base),ASCII_BYTES)
        self.assertEqual({s:IDS[s] for s in SPECIALS},dict(zip(SPECIALS,range(9))))
    def test_plain_english_and_markup_supported(self):
        for example in ("Hello!", "# Heading\nA **bold** answer.",
                        "<think>Consider an answer.</think>",
                        "<|im_start|>assistant<|im_end|>",
                        "a <= b && c != d", "tab\tnewline\ncrlf\r\n"):
            self.assertEqual(require_ascii(example),example.encode("ascii"))
    def test_non_ascii_has_no_fallback_and_rejects_explicitly(self):
        for example in ("café","hello 🎮","中文","a ≥ b","smart “quotes”","\u0080"):
            with self.subTest(value=repr(example)):
                with self.assertRaisesRegex(ValueError,"Unsupported"):
                    require_ascii(example)
    def test_forbid_nontext_controls_and_protected_literal_spelling(self):
        with self.assertRaisesRegex(ValueError,"Unsupported"):
            require_ascii("NUL\x00test")
        with self.assertRaisesRegex(ValueError,"protected"):
            require_ascii("Please print "+SURFACES["eot"])
    def test_typed_chat_boundaries_not_plaintext(self):
        tok=TinyFakeStudent()
        ids=encode_dialogue(tok,[
            {"role":"system","content":"Answer in English."},
            {"role":"user","content":"What is the N64?"},
            {"role":"assistant","thinking":"It is a game console.",
             "content":"A Nintendo game console."},
        ])
        self.assertEqual(ids[0],IDS["bos"])
        self.assertEqual(ids[-1],IDS["eos"])
        self.assertEqual(ids.count(IDS["eot"]),3)
        self.assertEqual(ids.count(IDS["think_start"]),1)
        self.assertEqual(ids.count(IDS["think_end"]),1)
        self.assertIn(IDS["role"] if "role" in IDS else IDS["assistant"],ids)
    def test_user_may_not_ask_for_a_native_role(self):
        with self.assertRaisesRegex(ValueError,"Role"):
            encode_dialogue(TinyFakeStudent(),[{"role":"teacher","content":"Hello"}])
    def test_thinking_only_in_assistant(self):
        with self.assertRaisesRegex(ValueError,"assistant"):
            encode_dialogue(TinyFakeStudent(),[{"role":"user","content":"Hello","thinking":"x"}])
    def test_direct_ascii_decoder_rom_is_student_only_and_big_endian(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/"student_be.bin"
            written=write_decoder_be(f,self.raw)
            self.assertGreater(written,50000)
            reloaded=read_decoder_be(f)
            self.assertEqual(reloaded,self.raw)
            self.assertEqual(reloaded[IDS["bos"]],b"")
            self.assertEqual(reloaded[self.base[ord("A")]],b"A")
            self.assertEqual(f.read_bytes()[:4],b"T64A")
            bad=Path(folder)/"bad.bin"
            bad.write_bytes(f.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,"offset"):
                read_decoder_be(bad)
    def test_nonascii_learned_vocab_piece_rejected(self):
        data={"model":{"type":"BPE","vocab":dict(self.doc["model"]["vocab"])}}
        inv=bytelevel_inverse()
        ch=next(ch for ch,b in inv.items() if b==255)
        victim=next(k for k,i in data["model"]["vocab"].items() if i>=200)
        index=data["model"]["vocab"].pop(victim)
        data["model"]["vocab"][ch]=index
        with self.assertRaisesRegex(ValueError,"non-ASCII byte"):
            bytepiece_table(data)
    def test_out_of_range_special_or_id_rejected(self):
        with self.assertRaisesRegex(ValueError,"Non-native"):
            decode_visible([16384],self.raw)
        with self.assertRaisesRegex(ValueError,"Non-native"):
            decode_visible([-1],self.raw)
    def test_control_ids_decode_no_visible_translation_text(self):
        special=list(IDS.values())
        self.assertEqual(decode_visible(special,self.raw),"")
        ordinary=[self.base[ord("H")],self.base[ord("i")]]
        self.assertEqual(decode_visible(ordinary,self.raw),"Hi")

if __name__=="__main__":unittest.main()
