import unittest

from .v8_packed_schedule import embedding_tiles


class PackedEmbeddingTest(unittest.TestCase):
    def test_q4_full_band(self):
        extent = dict(name="token_embd.weight", expert=None, row_start=104, rows=104,
                      cols=768, payload_offset=512, format="v6c-q4-k-slab8-be-half-v1")
        self.assertEqual(embedding_tiles(extent, 115),
                         dict(lane=3, image_offsets=[1696, 17088, 32480], tile_bytes=1184))

    def test_q4_tail_final_token(self):
        extent = dict(name="token_embd.weight", expert=None, row_start=31928, rows=72,
                      cols=768, payload_offset=1024, format="v6c-q4-k-slab8-be-half-v1")
        gather = embedding_tiles(extent, 31999)
        self.assertEqual(gather,
                         dict(lane=7, image_offsets=[10496, 21152, 31808], tile_bytes=1184))
        self.assertEqual(gather["image_offsets"][-1] + gather["tile_bytes"], 1024 + 31968)
        with self.assertRaises(ValueError):
            embedding_tiles(extent, 32000)

    def test_q6_tail_final_token(self):
        extent = dict(name="token_embd.weight", expert=None, row_start=31928, rows=72,
                      cols=768, payload_offset=1024, format="v6c-q6-k-slab8-be-half-v1")
        self.assertEqual(embedding_tiles(extent, 31999),
                         dict(lane=7, image_offsets=[14464, 29584, 44704], tile_bytes=1680))
