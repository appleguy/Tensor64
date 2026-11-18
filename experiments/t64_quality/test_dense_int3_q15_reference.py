import numpy as np
import tempfile
import unittest
from pathlib import Path
import torch

from experiments.t64_quality.export_dense_int3_q15 import c_reference, replay, source_tiles, wire


class DenseInt3ReferenceTest(unittest.TestCase):
    def test_lanes_full_codes_and_floor(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        dll = c_reference(tmp_path)
        codes = np.broadcast_to(np.arange(-4,4,dtype=np.int8)[None,None,:,None],(2,2,8,64)).copy()
        scales = np.array([[1,32767],[2,12345]],dtype=np.uint16)
        blob = wire(codes,scales)
        decoded = np.empty_like(codes)
        loaded = np.empty_like(scales)
        assert dll.t64_i3_q15_decode(blob,len(blob),16,128,decoded.ctypes.data,loaded.ctypes.data)
        assert np.array_equal(codes,decoded)
        assert np.array_equal(scales,loaded)
        a = np.zeros(128,dtype=np.int16)
        a[0] = -1
        a[64] = -1
        out = np.empty(16,dtype=np.int32)
        assert dll.t64_i3_q15_gemv(blob,len(blob),16,128,a.ctypes.data,out.ctypes.data)
        # Both tiles floor independently. Scale1/2 with code+1 and a=-1 yields -2, not 0.
        want = np.concatenate([np.floor_divide(-codes[:, r, :, 0].astype(np.int64)*scales[:,r,None],512)
                               .sum(axis=0) for r in range(2)])
        assert out[5]==-2
        assert np.array_equal(out,want)
        assert not dll.t64_i3_q15_gemv(blob,len(blob)-1,16,128,a.ctypes.data,out.ctypes.data)
        broken = blob[:-2] + b'\x00\x00'
        assert not dll.t64_i3_q15_gemv(broken,len(broken),16,128,a.ctypes.data,out.ctypes.data)
        a[0] = 8192
        assert not dll.t64_i3_q15_gemv(blob,len(blob),16,128,a.ctypes.data,out.ctypes.data)


    def test_score_rule_bitwise(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        w = (torch.arange(16*128,dtype=torch.float32).reshape(16,128).remainder(77)-38)/256
        w[:8,:64] = 0
        q,s = source_tiles(w)
        assert s[0,0]==1 and not q[0,0].any()
        assert replay(c_reference(tmp_path),wire(q,s),w,q,s)['bitwise_f32_outputs']==16*4
        w[0,0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            source_tiles(w)
