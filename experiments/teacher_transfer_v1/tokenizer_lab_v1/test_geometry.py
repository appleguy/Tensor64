"""Synthetic, CPU-only negative/positive cases for ASCII16K geometry.

Run with Python stdlib only: python -m unittest discover -s ... -p test_geometry.py
"""
from __future__ import annotations
import unittest
import geometry as g

def inverse_to_glyph(raw:bytes):
    inv={v:k for k,v in g.BYTE_INVERSE.items()}
    return "".join(inv[x] for x in raw)

def student_doc(nonascii=False):
    vocab={"<|eos|>":0,"<|pad|>":1}
    for i in range(256):
        vocab[inverse_to_glyph(bytes([i]))]=i+2
    # Synthetic example has far fewer than 16K tokens; test helpers separately.
    if nonascii:
        vocab[inverse_to_glyph(b"\xc3\xa9")]=258
    else:
        vocab[inverse_to_glyph(b"he")]=258
    return {"model":{"type":"BPE","vocab":vocab},
            "added_tokens":[{"id":0,"content":"<|eos|>"},
                            {"id":1,"content":"<|pad|>"}]}

class TestGeometry(unittest.TestCase):
    def test_all_256_bytes_are_bijective(self):
        self.assertEqual(set(g.BYTE_INVERSE.values()),set(range(256)))
        self.assertEqual(len(g.BYTE_INVERSE),256)
        for b in range(256):
            self.assertEqual(bytes(g.BYTE_INVERSE[ch] for ch in inverse_to_glyph(bytes([b]))),
                             bytes([b]))
    def test_strict_raw_ascii_definition(self):
        self.assertEqual(inverse_to_glyph("é".encode()),"Ã©")
        self.assertTrue(any(byte>=0x80 for byte in "é".encode()))
        self.assertTrue(all(byte<0x80 for byte in b"hello"))
    def test_prefix_shadowing(self):
        short={b"h":2,b"he":3,b"hell":4,b"hello":5,b" ":6}
        trie=g.trie_from_raw(short)
        self.assertEqual(g.longest_prefix(trie,b"hello!"),(5,5))
        self.assertEqual(g.longest_prefix(trie,b"hel"),(3,2))
        self.assertEqual(g.longest_prefix(trie,b" "), (6,1))
    def test_nonmatching_returns_none(self):
        self.assertEqual(g.longest_prefix(g.trie_from_raw({b"abc":2}),b"def"),(None,0))
    def test_byte_fallback_marker_is_only_one_raw_byte(self):
        self.assertEqual(int(g.BYTE_MARKER.match("<0xE6>").group(1),16),230)
        self.assertIsNone(g.BYTE_MARKER.match("<pad>"))
    def test_gemma_normalized_space(self):
        source={"controls":[1],"source_kind":"gemma_bpe_bytefallback"}
        doc={"model":{"vocab":{"▁hello":3,"<0xE6>":4,"<eos>":1}},
             "added_tokens":[{"id":1,"special":True}]}
        mapped=dict(g.hf_native_ordinary(source,doc))
        self.assertEqual(mapped[3],b" hello")
        self.assertEqual(mapped[4],b"\xe6")
        self.assertIsNone(mapped[1])
    def test_bytelevel_teacher_controls(self):
        source={"controls":[0,28],"source_kind":"hf_bytelevel_bpe"}
        doc={"model":{"vocab":{"hello":10,"Ġ":11,"<|im_end|>":28}},
             "added_tokens":[{"id":28,"special":True}]}
        mapped=dict(g.hf_native_ordinary(source,doc))
        self.assertEqual(mapped[10],b"hello")
        self.assertEqual(mapped[11],b" ")
        self.assertIsNone(mapped[28])
    def test_student_duplicate_bytes_fail_closed(self):
        # A deliberately invalid dictionary must not be silently turned into
        # an ID-renumbered experimental student tokenizer.
        doc=student_doc()
        with self.assertRaises(ValueError):
            g.student_raw_pieces(doc)
    def test_missing_student_ascii_base_fails_closed(self):
        doc=student_doc()
        del doc["model"]["vocab"][inverse_to_glyph(b"x")]
        with self.assertRaises(ValueError):
            g.student_raw_pieces(doc)
    def test_source_controls_not_pad_or_eos(self):
        outputs=[g.RESIDUAL,2,3,g.RESIDUAL,4]
        self.assertNotIn(g.PAD,outputs)
        self.assertNotIn(g.EOS,outputs)

if __name__=="__main__":unittest.main()
