import ctypes
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest
from codesign.numerics_v1.route_preserving import route_preserving

HERE=Path(__file__).resolve().parent

class RoutePreservingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        root=Path(cls.tmp.name); c=root/'x.c'; lib=root/'x.dylib'
        c.write_text('#include "route_preserving.h"\nint f(const float*x,const int16_t*q,size_t n,uint8_t*i,uint32_t*g){return t64_route_preserve(x,q,n,i,g);}\n')
        subprocess.run(['cc','-O2','-dynamiclib','-I',str(HERE),str(c),'-o',str(lib)],check=True)
        cls.fn=ctypes.CDLL(str(lib)).f
        cls.fn.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_int16),ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint8),ctypes.POINTER(ctypes.c_uint32)]
        cls.fn.restype=ctypes.c_int
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_c_python_exact_random_and_quantized_ties(self):
        rng=random.Random(1996)
        cases=[[0.0,0.0001,-1.0]]
        cases.extend([[struct.unpack('>f',struct.pack('>f',rng.uniform(-20,20)))[0] for _ in range(rng.randint(1,40))] for _ in range(500)])
        for values in cases:
            n=len(values); q=[round(x*256) for x in values]
            x=(ctypes.c_float*n)(*values); y=(ctypes.c_int16*n)(*q); i=ctypes.c_uint8(99); g=ctypes.c_uint32(99)
            self.assertEqual(self.fn(x,y,n,ctypes.byref(i),ctypes.byref(g)),1)
            self.assertEqual((i.value,g.value),route_preserving(values))
    def test_rejected_inputs_leave_output_untouched(self):
        for values,q in [([1.,1.],[256,256]),([float('nan'),0.],[0,0]),([1.,0.],[0,1])]:
            x=(ctypes.c_float*2)(*values); y=(ctypes.c_int16*2)(*q); i=ctypes.c_uint8(17); g=ctypes.c_uint32(23)
            self.assertEqual(self.fn(x,y,2,ctypes.byref(i),ctypes.byref(g)),0)
            self.assertEqual((i.value,g.value),(17,23))

if __name__=='__main__': unittest.main()
