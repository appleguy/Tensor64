"""ctypes adapters for pinned Ares and both existing independent C references."""
import ctypes as C
from pathlib import Path
if __package__:
    from .machine import State
else:
    from machine import State


class Ares:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.lib = C.CDLL(str(self.path))
        self.run = self.lib.equiv_execute
        self.run.argtypes = [C.POINTER(t) for t in (C.c_uint32,C.c_uint8,C.c_uint8,C.c_uint32,C.c_uint16,C.c_uint64,C.c_uint16)] + [C.c_uint]
        self.run.restype = C.c_int

    def execute(self, words, initial):
        if len(words)>1024 or len(initial)!=4096: raise ValueError('bad image size')
        code = (C.c_uint32*1024)(*words)
        inp = (C.c_uint8*4096).from_buffer_copy(initial)
        out, g, v = (C.c_uint8*4096)(), (C.c_uint32*32)(), (C.c_uint16*256)()
        acc, flags = (C.c_uint64*8)(), (C.c_uint16*3)()
        steps = self.run(code,inp,out,g,v,acc,flags,4096)
        if steps<0: raise ValueError('Ares instruction bound exceeded without BREAK')
        return State(bytes(out),tuple(g),tuple(tuple(v[8*r:8*r+8]) for r in range(32)),tuple(acc),tuple(flags),steps)


class Mat(C.Structure):
    _fields_ = [('rows',C.c_uint),('cols',C.c_uint),('codes',C.POINTER(C.c_uint8)),('scales',C.POINTER(C.c_uint8))]


class Quant(C.Structure):
    _fields_ = [('act',C.POINTER(C.c_int16)),('sums',C.POINTER(C.c_int32)),('scale',C.c_float),('cols',C.c_uint)]


class References:
    def __init__(self,path):
        self.lib = C.CDLL(str(Path(path).resolve()))
        self.lib.t64_gemv_i4_q6_checked.argtypes = [C.POINTER(Mat),C.POINTER(Quant),C.POINTER(C.c_int32)]
        self.lib.t64_gemv_i4_q6_checked.restype = C.c_int
        self.lib.oracle_gemv_q6.argtypes = [C.POINTER(Mat),C.POINTER(C.c_int16),C.POINTER(C.c_int32)]
        self.lib.oracle_gemv_q6.restype = C.c_bool

    def evaluate(self,weights,act,scales):
        codes = (C.c_uint8*1024).from_buffer_copy(weights)
        sb = b''.join(s.to_bytes(2,'big') for s in scales)
        ss = (C.c_uint8*8).from_buffer_copy(sb)
        acts, sums = (C.c_int16*64)(*act), (C.c_int32*1)(sum(act))
        mat,quant = Mat(32,64,codes,ss),Quant(acts,sums,1.0,64)
        a,b = (C.c_int32*32)(),(C.c_int32*32)()
        if self.lib.t64_gemv_i4_q6_checked(C.byref(mat),C.byref(quant),a)!=0: raise ValueError('C GEMV rejected tile')
        if not self.lib.oracle_gemv_q6(C.byref(mat),acts,b): raise ValueError('student_v1 rejected tile')
        if tuple(a)!=tuple(b): raise ValueError('C GEMV/student_v1 disagreement')
        return tuple(a)
