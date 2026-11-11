import unittest
import numpy as np
import codec

class CodecProperties(unittest.TestCase):
    def test_generated_and_adversarial(self):
        rng = np.random.default_rng(1939)
        for case in range(100):
            if case == 0: raw = bytes(codec.TILE)
            elif case == 1: raw = bytes([0xff])*codec.TILE
            elif case == 2: raw = bytes(np.tile(np.arange(256,dtype=np.uint8),4))
            else: raw = rng.integers(0, 16 if case % 2 else 256, codec.TILE, dtype=np.uint8).tobytes()
            self.assertEqual(codec.paired(codec.symbols(raw)), raw)
            book = codec.codebook(raw)
            is_raw, payload = codec.lossless_pack(raw, book)
            self.assertLessEqual(len(payload), codec.TILE)
            self.assertEqual(codec.lossless_decode(payload, book, is_raw), raw)
            q3 = codec.q3_pack(raw)
            self.assertEqual(len(q3), 768)
            # Oracle operates directly on the two original nibble streams.
            original = np.frombuffer(raw, np.uint8)
            values = np.stack((original & 15, (original >> 4) ^ 8), axis=1).reshape(-1).astype(np.int16)
            expected = np.clip((values - 8)//2, -4, 3)*2
            np.testing.assert_array_equal(codec.q3_decode(q3, 2048), expected)
        self.assertTrue(codec.lossless_pack(bytes(np.tile(np.arange(256,dtype=np.uint8),4)), bytes(range(7)))[0])
    def test_truncation(self):
        with self.assertRaises(ValueError): codec.lossless_decode(b'\0', bytes(range(7)), False)
        with self.assertRaises(ValueError): codec.q3_decode(b'', 1)


class MatrixProperties(unittest.TestCase):
    def test_boundaries_and_corruption(self):
        rng = np.random.default_rng(41)
        for count in (1, 2, 15, 16, 17):
            raw = rng.integers(0,256,count*codec.TILE,dtype=np.uint8).tobytes()
            data = codec.lossless_matrix_pack(raw)
            self.assertEqual(codec.lossless_matrix_decode(data,count),raw)
            self.assertLessEqual(len(data),64+((4*(count+1)+63)//64)*64+len(raw))
            with self.assertRaises(ValueError): codec.lossless_matrix_decode(data[:-1],count)
        with self.assertRaises(ValueError): codec.lossless_matrix_pack(b'bad')

class QuantizedDotProperties(unittest.TestCase):
    def test_integer_dot_matches_independent_oracle(self):
        rng = np.random.default_rng(8721)
        for _ in range(50):
            raw = rng.integers(0, 256, codec.TILE, dtype=np.uint8).tobytes()
            activation = rng.integers(-32768, 32768, codec.TILE*2, dtype=np.int64)
            restored = codec.q3_decode(codec.q3_pack(raw), codec.TILE*2).astype(np.int64)
            source = np.frombuffer(raw, np.uint8)
            original = np.stack((source & 15, (source >> 4) ^ 8), axis=1).reshape(-1).astype(np.int64)
            expected = np.clip((original-8)//2, -4, 3)*2
            self.assertEqual(int(restored @ activation), int(expected @ activation))

class RecordProperties(unittest.TestCase):
    def test_scales_and_gaps_survive(self):
        rng = np.random.default_rng(177)
        for length in (1, 63, 64, 127):
            raw = rng.integers(0,256,3*codec.TILE+length*3,dtype=np.uint8).tobytes()
            spans = [(length,codec.TILE), (2*length+codec.TILE,2*codec.TILE)]
            parts = codec.lossless_record_pack(raw,spans)
            self.assertEqual(codec.lossless_record_decode(parts,[codec.TILE,2*codec.TILE]),raw)
            with self.assertRaises(ValueError): codec.lossless_record_pack(raw,[(0,codec.TILE),(2,codec.TILE)])

if __name__ == '__main__': unittest.main()
