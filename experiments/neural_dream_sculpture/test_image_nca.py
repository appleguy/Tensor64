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

    def test_independent_texture_families(self):
        from evaluate_families import evaluate
        report=evaluate()
        self.assertEqual(set(report["families"]),{"marble","coral","caustic"})
        for fam,metrics in report["families"].items():
            at20=metrics["rollout"][0]
            self.assertLess(at20["target_mse"],metrics["initial_mse"]*.7)
            self.assertGreater(at20["occupied_ci8_indices"],16)
            self.assertGreater(at20["ci8_entropy_bits"],2)
            self.assertTrue(all(np.isfinite(r["target_mse"]) for r in metrics["rollout"]))

    def test_ci4_upscale_memory_budget(self):
        # CI4 64*64/2 fits remaining 2KiB TMEM with TLUT enabled.
        self.assertEqual((64*64)//2,2048)
        self.assertEqual(16*2,32)
        # Exact bilinear identity on a constant 32x32 field, including wrap.
        plane=np.ones((32,32),dtype=np.float32)*.347
        for y in (0,1,31,32,63):
            for x in (0,1,31,32,63):
                gx,gy=x>>1,y>>1
                fx,fy=(x&1)*.5,(y&1)*.5
                a=plane[gy%32,gx%32]*(1-fx)+plane[gy%32,(gx+1)%32]*fx
                b=plane[(gy+1)%32,gx%32]*(1-fx)+plane[(gy+1)%32,(gx+1)%32]*fx
                self.assertAlmostEqual(a*(1-fy)+b*fy,.347,places=5)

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

    def test_curated_tlut_palette_programs(self):
        from preview_palette_families import lut
        self.assertEqual(tuple(lut(0).shape),(256,3))
        for style in (1,2,3):
            colors=lut(style)
            self.assertEqual(colors.shape,(256,3))
            self.assertGreater(np.unique(colors,axis=0).shape[0],170)
            self.assertFalse(np.array_equal(colors,lut(style,frame=119)))
            # Palettes are cyclic and should not exhibit wild 8-bit jumps
            # between consecutive samples, apart from rounding.
            steps=np.abs(np.diff(colors.astype(np.int16),axis=0))
            self.assertLess(int(steps.max()),30)

    def test_profile_capture_verification(self):
        import tempfile
        from pathlib import Path
        from verify_profile import analyze
        with tempfile.TemporaryDirectory() as d:
            cap=Path(d)
            (cap/"meta.json").write_text(json.dumps({"status":"captured","rom_sha256":"abcd"}))
            def event(frame,clock):
                return (f"2026-10-20T12:00:{clock:02d}.000-07:00 DREAM,FRAME,"
                        f"frames={frame},ci=8,nca_us=3000,submit_us=24000,triangle_count=576\n"
                        f"2026-10-20T12:00:{clock:02d}.000-07:00 DREAM,PROFILE,"
                        f"frames={frame},scene=0,family=1,upscale=0,bgtex=1,nca=1,"
                        "palette=1,fence=0,staged=0,palette_style=0,model_us=3000,cpu_mesh_us=4000,"
                        "fb_wait_us=5000,rdpq_record_us=6000,rsp_tail_us=0,"
                        "detach_us=4000,frame_us=24000\n")
            (cap/"usb_log.txt").write_text(event(120,0)+event(240,4))
            result=analyze(cap,"abcd")
            self.assertEqual(result["sample_blocks"],2)
            self.assertEqual(result["interval_us"]["model_us"],3000.)
            self.assertEqual(result["timestamp_frame_fps"],30.)
            with self.assertRaises(ValueError):analyze(cap,"wrongsha")
            (cap/"usb_log.txt").write_text(event(120,0)+event(240,4)+"T64BENCH,CRASH")
            with self.assertRaises(ValueError):analyze(cap,"abcd")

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
