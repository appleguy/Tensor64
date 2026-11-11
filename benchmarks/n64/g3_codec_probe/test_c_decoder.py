"""Cross-language tests compile the portable decoder into a temporary library."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import codec

HERE = Path(__file__).resolve().parent
class CDecoder(unittest.TestCase):
    def test_random_and_adversarial_tiles(self):
        with tempfile.TemporaryDirectory() as temp:
            lib = Path(temp)/'codec.dylib'
            subprocess.run(['cc','-std=c99','-Wall','-Wextra','-Werror','-shared','-fPIC',str(HERE/'codec_ref.c'),'-o',str(lib)],check=True)
            decoder = ctypes.CDLL(str(lib))
            rng = np.random.default_rng(705)
            for i in range(100):
                tile = (bytes(1024) if i == 0 else rng.integers(0,256 if i % 2 else 16,1024,dtype=np.uint8).tobytes())
                book = codec.codebook(tile)
                raw, payload = codec.lossless_pack(tile,book)
                out = ctypes.create_string_buffer(1024)
                self.assertEqual(decoder.g3_lossless_tile_decode(payload,len(payload),book,raw,out),0)
                self.assertEqual(out.raw,tile)
                q3 = codec.q3_pack(tile)
                qout = (ctypes.c_int8*2048)()
                self.assertEqual(decoder.g3_q3_tile_decode(q3,len(q3),qout),0)
                np.testing.assert_array_equal(np.array(qout),codec.q3_decode(q3,2048))
                self.assertEqual(decoder.g3_q3_tile_decode(q3,1,qout),-1)
