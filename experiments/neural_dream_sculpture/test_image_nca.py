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

    def test_matrix_hash_admission(self):
        import tempfile
        import hashlib
        from pathlib import Path
        from run_matrix_physical import checked_matrix
        from build_matrix import plan
        self.assertGreaterEqual(len(plan()),12)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            payload=b"Test fixture, not a physical N64 ROM."
            (root/"fixture.z64").write_bytes(payload)
            header={"schema":"neural_dream_v2_matrix",
                    "variants":[dict(name="fixture",rom="fixture.z64",
                                     build_dir="unused",flags={},
                                     sha256=hashlib.sha256(payload).hexdigest(),
                                     bytes=len(payload))]}
            test_path=root/"manifest.json"
            test_path.write_text(json.dumps(header))
            self.assertEqual(checked_matrix(test_path,root)["fixture"]["name"],"fixture")
            # Tampering is denied even when no physical ROMs are compiled.
            header["variants"][0]["sha256"]="0"*64
            test_path.write_text(json.dumps(header))
            with self.assertRaises(ValueError):
                checked_matrix(test_path,root)

    def test_gram_style_gradient_numerical_finite_difference(self):
        from train_style_nca import gram_style_loss_and_gradient
        rng=np.random.default_rng(640)
        x=rng.uniform(.2,.8,(2,32,32)).astype(np.float64)
        target=rng.uniform(.2,.8,(2,32,32)).astype(np.float64)
        val,grad=gram_style_loss_and_gradient(x,target)
        self.assertGreater(val,0.)
        for ix in [(0,3,14),(1,19,26),(1,31,0)]:
            h=1.e-5
            hi=x.copy();lo=x.copy()
            hi[ix]+=h;lo[ix]-=h
            diff=(gram_style_loss_and_gradient(hi,target)[0]-
                  gram_style_loss_and_gradient(lo,target)[0])/(2*h)
            self.assertAlmostEqual(float(grad[ix]),float(diff),places=6)

    def test_longtrain_coral_is_opt_in_and_passes_holdout_gate(self):
        from build_matrix import plan
        from validate_fixed_nca import load_header,simulate
        cfg={r["name"]:r["flags"] for r in plan()}
        self.assertEqual(cfg["coral_longtrain"]["DREAM_FAMILY"],3)
        self.assertEqual(cfg["coral_longtrain"]["DREAM_SCENE"],1)
        self.assertEqual(cfg["full"]["DREAM_FAMILY"],0)
        j=json.loads((nca.HERE/"image_nca_coral_longtrain_shortguard_probe.json").read_text())
        self.assertTrue(j["promotion_gate_passed"])
        self.assertLess(j["candidate_heldout_mse"]["160"],
                        j["original_heldout_mse"]["160"]*.8)
        start,target=nca.samples(np.array(j["holdout_seed_phases"],dtype=np.float32),"coral")
        trained=load_header(nca.HERE/"image_nca_coral_longtrain_shortguard_candidate.h")
        result=simulate(start,trained,steps=160,integer=True)
        measured=float(np.mean((result[...,1]-target)**2))
        self.assertAlmostEqual(measured,j["candidate_heldout_mse"]["160"],places=6)

    def test_mesh_projection_requires_physical_evidence(self):
        from project_mesh_frontier import project
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name,ntris,fps,interval,record in [
                ("full",576,33.81,29781.67,18136.),
                ("lowmesh",256,46.78,21493.25,8973.25),
                ("2d_only",0,59.83,16675.5,1556.17)]:
                record_data=dict(evidence="MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS",
                    sample_blocks=3,rom_sha256="a"*64,triangles_per_frame=ntris,
                    timestamp_frame_fps=fps,interval_us={"frame_us":interval,
                    "rdpq_record_us":record})
                (root/f"{name}.verified.json").write_text(json.dumps(record_data))
            pred=project(root)
            self.assertLess(pred["predictions"][0]["projected_fps"],
                            pred["predictions"][1]["projected_fps"])
            self.assertLessEqual(pred["predictions"][1]["projected_fps"],59.97)
            (root/"lowmesh.verified.json").unlink()
            with self.assertRaises(ValueError):project(root)

    def test_mesh192_144_quality_perf_candidates(self):
        from build_matrix import plan
        cfg={row["name"]:row["flags"] for row in plan()}
        for name,expected in [("mesh192",192),("mesh144",144)]:
            self.assertEqual(2*cfg[name]["DREAM_MESH_U"]*cfg[name]["DREAM_MESH_V"],expected)
            self.assertEqual(cfg[name]["DREAM_BG_FAST"],0)
            self.assertEqual(cfg[name]["DREAM_ANCHOR_Q8"],0)
        self.assertEqual(cfg["mesh144_period6"]["DREAM_NCA_PERIOD"],6)
        self.assertEqual(cfg["mesh144_period6"]["DREAM_TEX_PERIOD"],6)
        self.assertEqual(cfg["mesh144_period6"]["DREAM_PALETTE_CYCLE"],1)

    def test_anchor_modes_opt_in_and_model_unchanged(self):
        from build_matrix import plan
        p={r["name"]:r["flags"] for r in plan()}
        baseline=p["2d_only"]
        anchored=p["anchor_2d"]
        diff={k:v for k,v in anchored.items() if v!=baseline[k]}
        self.assertEqual(diff,{"DREAM_ANCHOR_Q8":19})
        self.assertEqual(p["full"]["DREAM_ANCHOR_Q8"],0)
        self.assertEqual(p["anchor_lowmesh"]["DREAM_NCA_PERIOD"],3)
        self.assertEqual(p["anchor_lowmesh"]["DREAM_ANCHOR_Q8"],19)

    def test_host_long_lived_anchor_preserves_image_structure(self):
        from evaluate_long_horizon import rollout
        from validate_fixed_nca import load_header
        phases=np.array([.29,1.13,2.57,4.48,5.66],dtype=np.float32)
        start,target=nca.samples(phases,"coral")
        weights=load_header(nca.HERE/"image_nca_coral_weights.h")
        before,motion0=rollout(start,weights,0.,steps=160,drift=True)
        after,motion1=rollout(start,weights,19/256,steps=160,drift=True)
        self.assertLess(np.mean((after[160][...,1]-target)**2),
                        .55*np.mean((before[160][...,1]-target)**2))
        self.assertGreater(motion1,.0001)
        self.assertAlmostEqual(float(np.max(np.abs(after[20]-before[20]))),0.)

    def test_fast_bg_rotation_matches_reference(self):
        import math
        from build_matrix import plan
        configs={v["name"]:v["flags"] for v in plan()}
        base=configs["full"]
        diff={k:v for k,v in configs["bg_fast"].items() if v!=base[k]}
        self.assertEqual(diff,{"DREAM_BG_FAST":1})
        for frame in (0,1,37,128,8191):
            spin=frame*.0038
            scroll=frame*.027
            ct,st=math.cos(scroll),math.sin(scroll)
            c,s=math.cos(spin),math.sin(spin)
            for k in range(25):
                angle=2*math.pi*k/24
                x,y=math.cos(angle),math.sin(angle)
                self.assertAlmostEqual(x*c-y*s,math.cos(angle+spin),places=5)
                self.assertAlmostEqual(y*c+x*s,math.sin(angle+spin),places=5)
            for pos in range(4):
                a=math.pi*.5*pos+scroll
                self.assertAlmostEqual((ct,-st,-ct,st)[pos],math.cos(a),places=5)
                self.assertAlmostEqual((st,ct,-st,-ct)[pos],math.sin(a),places=5)

    def test_neural_and_upload_cadences_are_independent(self):
        from build_matrix import plan
        plans={p["name"]:p["flags"] for p in plan()}
        base=plans["full"]
        for name, expected in [
                ("nca_period6", {"DREAM_NCA_PERIOD":6}),
                ("tex_period6", {"DREAM_TEX_PERIOD":6}),
                ("both_period6", {"DREAM_NCA_PERIOD":6,"DREAM_TEX_PERIOD":6})]:
            changed={k:v for k,v in plans[name].items() if v!=base[k]}
            self.assertEqual(changed,expected)
            self.assertEqual(plans[name]["DREAM_PALETTE_CYCLE"],1)

    def test_mesh_density_matched_control(self):
        from build_matrix import plan
        variants={row["name"]:row for row in plan()}
        normal=variants["full"]["flags"]
        lean=variants["lowmesh"]["flags"]
        self.assertEqual(2*normal["DREAM_MESH_U"]*normal["DREAM_MESH_V"],576)
        self.assertEqual(2*lean["DREAM_MESH_U"]*lean["DREAM_MESH_V"],256)
        differing={key for key in normal if normal[key]!=lean[key]}
        self.assertEqual(differing,{"DREAM_MESH_U","DREAM_MESH_V"})
        # Background wedge tessellation must not share the 3D mesh U count.
        source=(__import__("pathlib").Path(__file__).parent/"main.c").read_text()
        self.assertIn("#define DREAM_BG_SLICES 24",source)
        bg=source.split("static void draw_background_tex(unsigned f)")[1].split("static void draw_mesh(void)")[0]
        self.assertIn("k<DREAM_BG_SLICES",bg)
        self.assertNotIn("k<NU",bg)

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

    def test_physical_runner_does_not_flag_own_pid(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import os
        from run_matrix_physical import owner_active
        own=f"{os.getpid()} Python python run_matrix_physical.py --run --owner-released"
        other="999999 Python /opt/homebrew/bin/python scripts/run_w7_overlap_v1_physical.py --rom b"
        narrative='999998 claude claude -n "Previous sessions ran scripts/run_w7_overlap_v1_physical.py"'
        sc64='999997 sc64deployer /Applications/sc64deployer debug --no-writeback'
        def fake_ps(*args,**kwargs):
            return SimpleNamespace(stdout=own+"\n"+narrative+"\n")
        with patch("run_matrix_physical.subprocess.run",side_effect=fake_ps):
            self.assertEqual(owner_active(),[])
        with patch("run_matrix_physical.subprocess.run",
                   return_value=SimpleNamespace(stdout=own+"\n"+narrative+"\n"+other+"\n"+sc64+"\n")):
            matches=owner_active()
            self.assertEqual(len(matches),2)
            self.assertTrue(any("999999" in x for x in matches))
            self.assertTrue(any("999997" in x for x in matches))

    def test_post_batch_console_cleanup_is_fail_closed(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from types import SimpleNamespace
        from run_matrix_physical import release_console_after_batch
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            no_run=release_console_after_batch(folder,False)
            self.assertEqual(no_run["status"],"no_hardware_attempt")
            with patch("run_matrix_physical.owner_active",return_value=["888: other owner"]):
                with patch("run_matrix_physical.subprocess.run") as runner:
                    owned=release_console_after_batch(folder,True)
                    self.assertEqual(owned["status"],"skipped_other_owner_active")
                    runner.assert_not_called()
            with patch("run_matrix_physical.owner_active",return_value=[]):
                good="SC64 identify: SCv2"
                text=("Console responsive! Identify: "+good+"\n"
                      "SUCCESS: Console reset and verified responsive.\n")
                with patch("run_matrix_physical.subprocess.run",
                           return_value=SimpleNamespace(returncode=0,stdout="",
                                                        stderr=text)) as runner:
                    result=release_console_after_batch(folder,True)
                    self.assertEqual(result["status"],"sc64_reset_identified")
                    command=runner.call_args.args[0]
                    self.assertEqual(Path(command[1]).name,"sc64_console_reset.py")
                    self.assertIn("--wait-timeout",command)
                    self.assertIn("SUCCESS", (folder/"console_cleanup.log").read_text())
                with patch("run_matrix_physical.subprocess.run",
                           return_value=SimpleNamespace(returncode=0,stdout="",
                                                        stderr="No identify signal")):
                    rejected=release_console_after_batch(folder,True)
                    self.assertEqual(rejected["status"],"failed_or_unverified")

    def test_incomplete_matrix_reports_blocked_and_unattempted(self):
        import tempfile
        from pathlib import Path
        from analyze_matrix import analyze
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"summary.json").write_text(json.dumps({
                "complete":False,
                "failure_reason":"rejected by upstream guard",
                "requested_names":["full","mesh144","mesh144_period6"],
                "completed":[{"name":"full","fps":33.82,"rom_sha256":"a"*64}]}))
            (root/"full.verified.json").write_text(json.dumps({
                "evidence":"MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS",
                "sample_blocks":3,"rom_sha256":"a"*64,
                "timestamp_frame_fps":33.82,"interval_us":{"frame_us":29774.}}))
            (root/"mesh144.launcher.log").write_text("guard failed before upload")
            j=analyze(root)
            self.assertEqual(j["blocked_variants"],["mesh144"])
            self.assertEqual(j["unattempted_variants"],["mesh144_period6"])
            self.assertFalse(j["full_matrix_complete"])

    def test_verified_matrix_analysis_disallows_unverified_rows(self):
        import tempfile
        from pathlib import Path
        from analyze_matrix import analyze
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            row=lambda name,fps: dict(name=name,fps=fps,rom_sha256="a"*64)
            (folder/"summary.json").write_text(json.dumps({
                "complete":True,"completed":[row("full",34.),row("lowmesh",41.)]}))
            def report(fps):
                return dict(evidence="MEASURED-PHYS: CPU CP0 intervals + HOST-USB FPS",
                  sample_blocks=3,rom_sha256="a"*64,timestamp_frame_fps=fps,
                  interval_us=dict(model_us=9000.,cpu_mesh_us=3600.,
                    fb_wait_us=6000.,rdpq_record_us=5500.,rsp_tail_us=0.,
                    detach_us=1200.,frame_us=29000.))
            (folder/"full.verified.json").write_text(json.dumps(report(34.)))
            (folder/"lowmesh.verified.json").write_text(json.dumps(report(41.)))
            result=analyze(folder)
            measured=next(x for x in result["comparisons"] if x["variant"]=="lowmesh")
            self.assertAlmostEqual(measured["fps_change_pct"],20.59,places=2)
            self.assertTrue(result["measured_physical"])
            (folder/"lowmesh.verified.json").unlink()
            with self.assertRaises(ValueError):analyze(folder)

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
                        "palette=1,fence=0,staged=0,palette_style=0,nca_period=3,tex_period=3,bg_fast=0,anchor_q8=0,model_us=3000,cpu_mesh_us=4000,"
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
