"""Small deterministic format and control checks. probe.py calendar checks the linked loops."""
import struct
import unittest
from . import check, price, probe
from codesign.rsp_superopt.verify import machine
from codesign.event_sim import haidass_exact_traffic as h


class UnpackTests(unittest.TestCase):
    def test_all_signed_bytes_per_column(self):
        for offset in range(32):
            weights=[[(32*i+j+offset)%256-128 for j in range(32)] for i in range(32)]
            packed=check.transpose(weights)
            for i,row in enumerate(weights):
                for j,x in enumerate(row):
                    start=192*(i//8)+96*(j//16)+2*(i%8)
                    field=(j//4)%4
                    word=struct.unpack_from(">H",packed,start+16*field)[0]
                    side=struct.unpack_from(">H",packed,start+64+16*(field//2))[0]>>(8*(field%2))
                    hi=(word&63,(word>>6)&63,(word>>12)|((side&192)>>2),side&63)[j%4]
                    self.assertEqual(x,hi*4-128+(x&3))

    def test_negative_planar_sums(self):
        check.isa=machine.base
        values=[-(1<<31),-65537,-65536,-1,0,65535,65536,(1<<31)-1]
        halves=[v&65535 for v in values]+[(v>>16)&65535 for v in values]
        self.assertEqual(check.sums(struct.pack(">16H",*halves)*4),values*4)

    def test_overlap_keeps_native_band_live(self):
        bands=[(h.CART+i*h.BAND,h.RING+i%7*h.BAND,max(0,2*(i-6))) for i in range(h.N)]
        curve=[[16384,15119,15038],[65536,60116,60038]]
        self.assertEqual(price.eight_job(h,bands,curve)["fragments_high"],433)
        bands[10]=(bands[10][0],bands[9][1],bands[10][2])
        with self.assertRaisesRegex(ValueError,"lease"):
            price.eight_job(h,bands,curve)

    def test_same_activation_all_row_chunks(self):
        for style in range(11):
            first=check.lanes(style,3,0)[1]
            for part in range(1,4):
                self.assertEqual(check.lanes(style,3,part)[1],first)

    def test_single_sdk_hook(self):
        overlay=probe.source()
        self.assertEqual(overlay.count("RSPQ_DefineCommand HX_Entry, 16"),1)
        self.assertIn("bnez a3, H8_Total",overlay)
        self.assertIn("HX_Command H6,6",overlay)
        self.assertIn("HX_Command H8,8",overlay)


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.295
