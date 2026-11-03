#!/usr/bin/env python3
"""Synthetic GGUF byte parser regression; never loads teacher checkpoints."""
import struct
import tempfile
import unittest
from pathlib import Path

from inspect_gguf_metadata import inspect

def s(x):
    b=x.encode("utf-8")
    return struct.pack("<Q",len(b))+b

def minimal():
    b=bytearray(b"GGUF"+struct.pack("<IQQ",3,1,4))
    def key(k,t,val):
        b.extend(s(k))
        b.extend(struct.pack("<I",t))
        b.extend(val)
    key("general.architecture",8,s("mellum"))
    key("mellum.context_length",4,struct.pack("<I",131072))
    key("tokenizer.ggml.eos_token_id",4,struct.pack("<I",28))
    key("tokenizer.ggml.tokens",9,struct.pack("<IQ",8,2)+s("hello")+s("world"))
    b.extend(s("output.weight"))
    b.extend(struct.pack("<IQQIQ",2,2304,98304,8,0))
    return bytes(b)

class GGUFInspectorTests(unittest.TestCase):
    def test_minimal_header_metadata_and_q8_head(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"test.gguf"
            p.write_bytes(minimal()+b"weight bytes are not needed")
            d=inspect(p)
            self.assertEqual(d["metadata_scalars"]["general.architecture"],"mellum")
            self.assertEqual(d["metadata_scalars"]["tokenizer.ggml.eos_token_id"],28)
            self.assertEqual(d["metadata_scalars"]["mellum.context_length"],131072)
            self.assertEqual(d["selected_array_counts"]["tokenizer.ggml.tokens"]["count"],2)
            self.assertEqual(d["named_head_and_embedding_tensors"][0]["dimensions"],[2304,98304])
            self.assertEqual(d["named_head_and_embedding_tensors"][0]["ggml_dtype"],8)
            self.assertEqual(d["ggml_tensor_type_histogram"],{"8":1})
            self.assertEqual(d["header_bytes"],len(minimal()))
            self.assertFalse(d["gpu_used"])
    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.gguf"
            p.write_bytes(b"XXXXX")
            with self.assertRaises(ValueError):inspect(p)
    def test_truncation_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.gguf"
            p.write_bytes(minimal()[:-5])
            with self.assertRaises(ValueError):inspect(p)
    def test_count_bound_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.gguf"
            p.write_bytes(b"GGUF"+struct.pack("<IQQ",3,1_000_001,0))
            with self.assertRaises(ValueError):inspect(p)

if __name__=="__main__":
    unittest.main()
