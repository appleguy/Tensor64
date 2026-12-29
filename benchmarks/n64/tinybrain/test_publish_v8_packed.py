"""Synthetic producer parity, extent geometry and malformed-input tests."""
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import publish_v8_packed as pub
from codesign.event_sim import v6_consumer_pack as codec
import v8_value_stripe32 as stripe
import v8_value_v6r as v6r


class PublisherTest(unittest.TestCase):
    def test_q4_q6_parity_with_existing_band_encoder(self):
        for shape in ("gate4", "dn4", "dn6", "head6"):
            kind, rows, slabs = codec.SHAPES[shape]
            native = bytes((i * 17 + i // 71) % 256 for i in range(rows * slabs * codec.NATIVE[kind]))
            self.assertEqual(pub.encode_band(kind, slabs * 256, rows, native), codec.encode_band(shape, native))

    def test_v6r_parity_and_independent_byte_mapping(self):
        native = bytes((i * 29 + i // 23) % 256 for i in range(v6r.BAND))
        packed = pub.encode_band("q8", 768, 64, native)
        self.assertEqual(packed, v6r.pack_band(native))
        self.assertNotEqual(packed, stripe.pack_band(native))
        for slab in range(3):
            for tile in range(8):
                for group in range(8):
                    for lane in range(8):
                        src = ((tile * 8 + lane) * 24 + slab * 8 + group) * 34
                        base = (slab * 8 + tile) * 2176
                        self.assertEqual(packed[base + 2048 + group*16 + lane*2:base + 2050 + group*16 + lane*2], native[src:src+2])
                        self.assertEqual(packed[base + group*256 + lane:base + group*256 + lane + 256:8], native[src+2:src+34])

    def test_head_tail_extents_preserve_halves_and_padding(self):
        rows, cols = 176, 768
        native = bytes((i * 7 + i // 113) % 256 for i in range(rows * 3 * 210))
        sink = io.BytesIO()
        manifest = pub.publish([("token_embd.weight", None, "q6", cols, rows, 1, 104, native)], sink)
        full, tail = manifest["extents"]
        self.assertEqual([(e["row_start"],e["rows"],e["valid_bytes"],e["padded_bytes"]) for e in (full,tail)],
                         [(0,104,65520,65536),(104,72,45360,45568)])
        self.assertEqual(manifest["tied_embedding_head"], "token_embd.weight")
        data = sink.getvalue()
        for e in (full, tail):
            self.assertEqual(e["offset"], e["payload_offset"])
            self.assertEqual(e["offset"] % 512, 0)
            self.assertEqual(data[e["offset"]+e["valid_bytes"]:e["offset"]+e["padded_bytes"]], bytes(e["padded_bytes"]-e["valid_bytes"]))
            for slab in range(3):
                for tile in range(e["rows"] // 8):
                    at = e["payload_offset"] + (slab * (e["rows"] // 8) + tile) * 1680
                    for lane in range(8):
                        native_at = ((e["row_start"] + tile*8 + lane)*3 + slab)*210
                        self.assertEqual(codec.unpack_lane("q6", data[at:at+1680], lane), native[native_at:native_at+210])
        self.assertEqual(len(data), manifest["image_bytes"])

    def test_combined_geometry_and_q4_tied_lanes(self):
        self.assertEqual(pub.matrix_spec("token_embd.weight", combined=True),
                         ("q4", 768, 32000, 1, 104))
        for layer in range(12):
            self.assertEqual(pub.matrix_spec(f"blk.{layer}.ffn_down_exps.weight",
                                             layer, combined=True),
                             ("q4", 512, 768, 24, 64))
        native = bytes((i * 17 + i // 71) % 256 for i in range(176 * 3 * 144))
        sink = io.BytesIO()
        manifest = pub.publish([("token_embd.weight", None, "q4", 768, 176, 1, 104, native)], sink)
        full, tail = manifest["extents"]
        self.assertEqual([(e["rows"], e["valid_bytes"], e["padded_bytes"]) for e in (full, tail)],
                         [(104, 46176, 46592), (72, 31968, 32256)])
        for extent in (full, tail):
            for row in (0, extent["rows"] - 1):
                for slab in range(3):
                    at = extent["offset"] + (slab * (extent["rows"] // 8) + row // 8) * 1184
                    start = ((extent["row_start"] + row) * 3 + slab) * 144
                    self.assertEqual(codec.unpack_lane("q4", sink.getvalue()[at:at + 1184], row % 8),
                                     native[start:start + 144])

    def test_combined_rejects_wrong_image_length(self):
        with self.assertRaisesRegex(ValueError, "image header or length"):
            pub.plan_combined(SimpleNamespace(data=bytes(32), alignment=32, data_offset=32))

    def test_reject_bad_shapes_lengths_and_duplicates(self):
        with self.assertRaises(ValueError): pub.encode_band("q8", 768, 64, bytes(v6r.BAND-1))
        with self.assertRaises(ValueError): pub.encode_band("q6", 768, 71, b"")
        with self.assertRaises(ValueError): pub.encode_band("q4", 768, 64, b"")
        job = ("duplicate", None, "raw", 1, 1, 1, 0, b"x")
        with self.assertRaisesRegex(ValueError, "duplicate"): pub.publish([job,job], io.BytesIO())
        with self.assertRaises(ValueError): pub.matrix_spec("blk.0.unknown.weight", 0)
        with self.assertRaisesRegex(ValueError, "band geometry"):
            pub.publish([("x",None,"q6",768,72,1,104,b"x")], io.BytesIO())

    def test_incompatible_and_truncated_directories_rejected(self):
        names = ["output_norm.weight", "token_embd.weight"]
        roles = ("attn_k", "attn_q", "attn_output", "attn_v", "ffn_down_exps",
                 "ffn_gate_exps", "ffn_up_exps", "ffn_gate_inp", "attn_norm", "ffn_norm")
        names += [f"blk.{layer}.{role}.weight" for layer in range(12) for role in roles]
        tensors = [SimpleNamespace(name=n) for n in names]
        tensors[0] = SimpleNamespace(name=names[0], tensor_type=SimpleNamespace(name="F32"),
                                     shape=(767,), n_bytes=3072, data_offset=0)
        q4 = SimpleNamespace(tensors=tensors, data=bytes(3072), data_offset=32)
        q8 = SimpleNamespace(tensors=tensors, data=bytes(3072))
        with patch.object(pub.export_v8, "stripe32_segments", side_effect=lambda *a, **k: iter([(0,b"")])):
            with self.assertRaisesRegex(ValueError, "incompatible tensor"):
                pub.plan(q4,q8)
            tensors[0].shape = (768,)
            tensors[0].data_offset = 1
            with self.assertRaisesRegex(ValueError, "truncated tensor"):
                pub.plan(q4,q8)


if __name__ == "__main__":
    unittest.main()

# Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24
