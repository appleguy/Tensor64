#!/usr/bin/env python3
"""Host-only quality, gradient, Q8/fixed and framebuffer protocol tests."""
import json, unittest
import numpy as np
import train_image_nca as nca
import validate_fixed_nca as fixed
import parse_framebuffer as fb

class ImageNCATests(unittest.TestCase):
    def test_image_space_generalization(self):
        m=json.loads((nca.HERE/"image_nca_metrics.json").read_text())
        self.assertEqual(m["heldout_images"],5)
        self.assertEqual(m["q8_weight_params"],144)
        self.assertLess(m["q8_mse"],m["untrained_mse"]*.50)
        self.assertGreater(m["spatial_std"],.18)

    def test_fixed_point_accuracy(self):
        result=fixed.test()
        self.assertLess(result["fixed_div_float_mse"],.0006)
        self.assertLess(result["fixed_l2_degradation_pct"],8.)

    def test_unrolled_gradient_finite_difference(self):
        initial,target=nca.samples([.31])
        params=nca.init_params()
        _,grads,_=nca.gradients(initial,target,params)
        for k,index in [(0,(2,3)),(2,(3,1)),(3,(1,))]:
            delta=1e-3
            before=float(params[k][index])
            params[k][index]=before+delta
            plus=nca.gradients(initial,target,params)[0]
            params[k][index]=before-delta
            minus=nca.gradients(initial,target,params)[0]
            params[k][index]=before
            estimated=(plus-minus)/(2*delta)
            actual=float(grads[k][index])
            self.assertAlmostEqual(estimated,actual,delta=max(.001,abs(estimated)*.1))

    def test_synthetic_framebuffer_provenance(self):
        chunks=["DREAM,PIX_BEGIN,width=80,height=60,stride=4,format=RGBA16,frame=119"]
        signature=0
        for y in range(60):
            line=[]
            for x in range(80):
                pixel=((x%32)<<11)|((y%32)<<6)|(((x+y)%32)<<1)|1
                signature^=pixel+(x*257+y*13)
                line.append(f"{pixel:04x}")
            chunks.append(f"DREAM,PIX,row={y},data={''.join(line)}")
        chunks.append(f"DREAM,PIX_END,frame=119,xor={signature&0xffffffff:08x}")
        rgb,metadata=fb.parse("\n".join(chunks))
        self.assertEqual(rgb.shape,(240,320,3))
        self.assertGreater(metadata["unique_colors"],100)
        with self.assertRaises(ValueError):
            fb.parse("\n".join(chunks[:-2]+chunks[-1:]))

if __name__=="__main__":unittest.main()
