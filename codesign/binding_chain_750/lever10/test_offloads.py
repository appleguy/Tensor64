"""Run actual linked RSP instructions in Ares, compare independent C/Python oracles."""
import ctypes
import json
from pathlib import Path
import random
import unittest

HERE = Path(__file__).resolve().parent
ENTRY = (0x288, 0x3a8)  # mips64-elf-nm, linked .text offset


def as_expert_raw(values):
    assert len(values) == 640
    raw = bytearray(2560)
    for g in range(80):
        for lane in range(8):
            v = values[g * 8 + lane] & 0xffffffff
            i = g * 32 + lane * 2
            raw[i:i+2] = (v & 0xffff).to_bytes(2, 'big')
            raw[i+16:i+18] = (v >> 16).to_bytes(2, 'big')
    return bytes(raw)


def as_quant_raw(values):
    assert len(values) == 512
    return b''.join(int(v).to_bytes(2, 'big', signed=True) for v in values)


class Kernel:
    def __init__(self):
        self.imem=(HERE/'rsp_offloads.imem').read_bytes()
        self.dmem=(HERE/'rsp_offloads.dmem').read_bytes()
        self.lib=ctypes.CDLL(str(HERE/'libares_offloads.dylib'))
        u8p=ctypes.POINTER(ctypes.c_uint8)
        self.fn=self.lib.t64_offload_ares
        self.fn.argtypes=[u8p, ctypes.c_uint,u8p,ctypes.c_uint,
            ctypes.c_uint,ctypes.c_uint,u8p,ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32)]
        self.fn.restype=ctypes.c_int

    def run(self,mode,raw):
        output=(ctypes.c_int32*(640 if mode==0 else 8))()
        ins=ctypes.c_uint32();cycles=ctypes.c_uint64()
        dmas=ctypes.c_uint32(); dma_bytes=ctypes.c_uint32()
        i=(ctypes.c_uint8*len(self.imem)).from_buffer_copy(self.imem)
        d=(ctypes.c_uint8*len(self.dmem)).from_buffer_copy(self.dmem)
        x=(ctypes.c_uint8*len(raw)).from_buffer_copy(raw)
        rc=self.fn(i,len(i),d,len(d),ENTRY[mode],mode,x,output,
            ctypes.byref(ins),ctypes.byref(cycles),ctypes.byref(dmas),ctypes.byref(dma_bytes))
        if rc: raise RuntimeError(f'Ares mode={mode} rc={rc} instr={ins.value} dma={dmas.value}')
        return list(output),dict(instructions=ins.value,rsp_cycles=cycles.value,
                                 sp_dmas=dmas.value,sp_dma_bytes=dma_bytes.value)


class OffloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.k=Kernel()

    def test_expert_unpack_edges(self):
        x=[-2147483648,-1,0,1,2147483647,32767,65535,-65536]*80
        got,receipt=self.k.run(0,as_expert_raw(x))
        self.assertEqual(got,x);self.assertEqual(receipt['sp_dmas'],4)

    def test_expert_unpack_random(self):
        r=random.Random(101)
        for _ in range(3):
            x=[r.randrange(-2147483648,2147483648) for _ in range(640)]
            got,_=self.k.run(0,as_expert_raw(x));self.assertEqual(got,x)

    def test_quant_sums_edges(self):
        for x in ([8191,-8191]*256,[-32768]*512,[32767]*512):
            got,receipt=self.k.run(1,as_quant_raw(x))
            self.assertEqual(got,[sum(x[g*64:(g+1)*64]) for g in range(8)])
            self.assertEqual(receipt['sp_dmas'],2)

    def test_quant_sums_random(self):
        r=random.Random(211)
        for _ in range(3):
            x=[r.randint(-8191,8191) for _ in range(512)]
            got,_=self.k.run(1,as_quant_raw(x))
            self.assertEqual(got,[sum(x[g*64:(g+1)*64]) for g in range(8)])

if __name__=='__main__':unittest.main()
