"""HOST: source-bound synthetic packed lookup, not a full decoder."""
import ctypes
import hashlib
import pathlib
import random
import subprocess
import tempfile
import unittest
import numpy as np
import torch
import export_tile_bits_v2 as ex
from test_engram_checkpoint_address_v2 import MODEL, hash_multipliers, engram_v2_indices

HERE = pathlib.Path(__file__).resolve().parent
U32 = ctypes.c_uint32

class PackedLookup(unittest.TestCase):
    def test_lookup_and_fail_closed(self):
        self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                         '74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced')
        self.assertEqual(hashlib.sha256((HERE/'export_tile_bits_v2.py').read_bytes()).hexdigest(),
                         '3365160aef72157575aaf73040acfcf44718da6a4293239732adc3e712a1d457')
        with tempfile.TemporaryDirectory() as td:
            lib = pathlib.Path(td)/'lookup.dylib'
            subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared',
                            *(str(HERE/f) for f in ('engram_address_v2.c','engram_context_v2.c','engram_lookup_v2.c')),
                            '-o',str(lib)],check=True)
            fn=ctypes.CDLL(str(lib)).engram_lookup_v2
            p=ctypes.POINTER
            fn.argtypes=[p(U32),ctypes.c_size_t,p(U32),ctypes.c_size_t,ctypes.c_size_t,U32,p(U32),U32,
                         p(ctypes.c_uint8),ctypes.c_size_t,p(U32),p(ctypes.c_int8),p(ctypes.c_uint16)]
            fn.restype=ctypes.c_int
            rng=np.random.default_rng(34002)
            rows=257
            table=ex.pack_rows_int4_fp16(rng.normal(size=(rows,64)).astype(np.float32))
            tab=(ctypes.c_uint8*len(table)).from_buffer_copy(table)
            tokens=[random.Random(123+i).randrange(16384) for i in range(30)]
            tok=(U32*len(tokens))(*tokens)
            left=[2,16383]; la=(U32*len(left))(*left)
            for oi, order in enumerate((2,3)):
                for head in range(4):
                    mult=(U32*(order+1))(*hash_multipliers(order,head,0))
                    ref=engram_v2_indices(torch.tensor([tokens]),(2,3),4,(rows,rows),16384,torch.tensor([left]))[oi][head][0].tolist()
                    scratch=(U32*len(tokens))(); codes=(ctypes.c_int8*(len(tokens)*64))(); scales=(ctypes.c_uint16*len(tokens))()
                    self.assertEqual(fn(la,2,tok,len(tokens),order,16384,mult,rows,tab,len(table),scratch,codes,scales),0)
                    self.assertEqual(list(scratch),ref)
                    for i,idx in enumerate(ref):
                        row=table[idx*34:(idx+1)*34]
                        expected=[((row[j//2]>>(4*(j%2)))&15)-8 for j in range(64)]
                        self.assertEqual(list(codes[i*64:(i+1)*64]),expected)
                        self.assertEqual(scales[i],int.from_bytes(row[32:34],'big'))
                    codes[0]=73; scales[0]=0xbeef
                    self.assertEqual(fn(la,2,tok,len(tokens),order,16384,mult,rows,tab,len(table)-1,scratch,codes,scales),-1)
                    self.assertEqual((codes[0],scales[0]),(73,0xbeef))
                    bad=(U32*2)(1,16384)
                    self.assertEqual(fn(la,2,bad,2,order,16384,mult,rows,tab,len(table),scratch,codes,scales),-1)
                    self.assertEqual((codes[0],scales[0]),(73,0xbeef))

if __name__ == '__main__': unittest.main()
