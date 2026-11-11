"""Verify simulated Q6 head dots feed the candidate C/PyTorch epilogue identically."""
import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest
import numpy as np
import torch
from experiments.t64_quality.e2e_decoder_v1 import blobfmt
from experiments.t64_quality.e2e_decoder_v1.sim_e2e_v1 import Mat
from codesign.numerics_v1.epilogue_reference import epilogue_q16

HERE=Path(__file__).resolve().parent

class HeadSimulationTest(unittest.TestCase):
    def test_q6_tiles_and_both_epilogues(self):
        rng=np.random.default_rng(1996)
        codes=rng.integers(-8,8,(16,128),dtype=np.int8)
        scales=rng.integers(1,32768,(2,2),dtype=np.int64)
        a,b=blobfmt.pack_tiles(codes,scales)
        mat=Mat(a,b,16,128)
        act=rng.integers(-8191,8192,128,dtype=np.int16)
        dots=mat.gemv_q6(act)
        independent=[]
        for row in range(16):
            total=0
            for group in range(2):
                dot=sum(int(codes[row,group*64+j])*int(act[group*64+j]) for j in range(64))
                total+=(dot*int(scales[row//8,group]))//512
            independent.append(total)
        self.assertEqual(dots.tolist(),independent)
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root=Path(d); source=root/'t.c'; lib=root/'t.dylib'
            source.write_text('#include "epilogue_candidate.h"\nint f(int32_t q,uint32_t s,int32_t *o){return t64_epilogue_q16(q,s,o);}\n')
            subprocess.run(['cc','-O2','-dynamiclib','-I',str(HERE),str(source),'-o',str(lib)],check=True)
            fn=ctypes.CDLL(str(lib)).f
            fn.argtypes=[ctypes.c_int32,ctypes.c_uint32,ctypes.POINTER(ctypes.c_int32)]
            scale=1<<20
            expected=epilogue_q16(torch.from_numpy(dots),scale).tolist()
            for dot,exp in zip(dots,expected):
                out=ctypes.c_int32(); self.assertEqual(fn(int(dot),scale,ctypes.byref(out)),1)
                self.assertEqual(out.value,exp)

if __name__=='__main__': unittest.main()
