"""Physical stage-window parser and evidence boundary tests."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from .life_physical_profile import analyze_capture, compare_physical_arms


class LifePhysicalProfileTests(unittest.TestCase):
    def fixture(self, root: Path):
        (root/"3_pipeline").mkdir(exist_ok=True)
        raw = "\n".join([
            "2026-10-24T09:16:45Z LIFE,FINE,bands=10,rows_per_band=24,simulation_cells=122880,phase_bytes=245760,energy_bytes=122880,screen_bytes=491520,dirty_bytes_per_frame=49152,wait_ms=0,cpu=1,rsp=1,rdp=0",
            "2026-10-24T09:16:45Z LIFE,V20_RSP_ENABLED,tiles_per_generation=240,tiles_per_band=24,cells=122880",
            "2026-10-24T09:16:45Z LIFE,PIPELINE,tiles=480,submit_ticks=2117,prepare_overlap_ticks=13410,post_prepare_join_ticks=893,scatter_ticks=5135",
            "2026-10-24T09:16:46Z LIFE,PROFILE,frames=48,bands=10,macro_ticks_per_frame=3650000,fine_ticks_per_frame=536410,texture_ticks_per_frame=1150000,paint_flush_ticks_per_frame=443000",
            "2026-10-24T09:16:47Z LIFE,CPU_SPLIT,steps=16,neural=3127000,snapshot=85700,clear=28000,particle=207000,trail=415000,other=180,active_mean=3100,flags=1:1",
        ])+"\n"
        raw_bytes = raw.encode("utf-8")
        (root/"3_pipeline"/"usb_log.txt").write_bytes(raw_bytes)
        meta={"state":"passed_console_parked_on_teardown",
              "identity":"SC64 identify: SCv2",
              "roms":{"pipeline":["life_pipeline.z64","a"*64]}}
        record={"errors":[],"sha256_log":sha256(raw_bytes).hexdigest()}
        (root/"meta.json").write_text(json.dumps(meta))
        (root/"3_pipeline"/"result.json").write_text(json.dumps(record))
        return root

    def test_raw_stage_windows_and_unresolved_rsp(self):
        with tempfile.TemporaryDirectory() as folder:
            root=self.fixture(Path(folder))
            r=analyze_capture(root,"3_pipeline")
            self.assertEqual(r["source_evidence"],"MEASURED-PHYS-USB")
            self.assertEqual(r["source_rom_sha256"],"a"*64)
            self.assertEqual(r["geometry"]["tiles_per_band"],24)
            self.assertEqual(r["pipeline"]["serial_cpu_window_sum_ticks_per_tile"],21555)
            self.assertEqual(r["pipeline"]["fine_windows_scaled_ticks_per_display_iteration"],517320)
            self.assertEqual(r["pipeline"]["scaled_window_residual_ticks_per_display_iteration"],19090)
            self.assertIsNone(r["pipeline"]["rsp_execution_ticks"])
            self.assertIsNone(r["pipeline"]["rsp_wait_component_of_join_ticks"])
            self.assertEqual(r["cpu_split"]["median_active_cells"],3100)
            self.assertEqual(r["cpu_split"]["mote_active_list"],1)

    def test_raw_sha_and_teardown_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root=self.fixture(Path(folder))
            (root/"3_pipeline"/"usb_log.txt").write_text("tampered")
            with self.assertRaisesRegex(ValueError,"SHA"):
                analyze_capture(root,"3_pipeline")
            root=self.fixture(Path(folder))
            meta=json.loads((root/"meta.json").read_text())
            meta["state"]="running"
            (root/"meta.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"teardown"):
                analyze_capture(root,"3_pipeline")

    def test_geometry_or_stage_window_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=self.fixture(Path(folder))
            raw=(root/"3_pipeline"/"usb_log.txt").read_text()
            raw=raw.replace("cells=122880", "cells=61440")
            (root/"3_pipeline"/"usb_log.txt").write_text(raw)
            meta=json.loads((root/"3_pipeline"/"result.json").read_text())
            meta["sha256_log"]=sha256(raw.encode()).hexdigest()
            (root/"3_pipeline"/"result.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"RSP cell count"):
                analyze_capture(root,"3_pipeline")

    def test_synthetic_paired_physical_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            root=self.fixture(Path(folder))
            first=root/"3_pipeline"
            second=root/"4_candidate"
            second.mkdir()
            raw=(first/"usb_log.txt").read_text()
            raw=raw.replace("macro_ticks_per_frame=3650000",
                            "macro_ticks_per_frame=3200000")
            (second/"usb_log.txt").write_text(raw)
            record={"errors":[],"sha256_log":sha256(raw.encode()).hexdigest(),
                    "display_iter_per_s":16}
            (second/"result.json").write_text(json.dumps(record))
            original=json.loads((first/"result.json").read_text())
            original["display_iter_per_s"]=12
            (first/"result.json").write_text(json.dumps(original))
            meta=json.loads((root/"meta.json").read_text())
            meta["roms"]["candidate"]=["candidate.z64","b"*64]
            (root/"meta.json").write_text(json.dumps(meta))
            comparison=compare_physical_arms(root,"3_pipeline","4_candidate")
            self.assertAlmostEqual(comparison["display_iterations_per_second"]["gain_pct"],33.3333333,places=4)
            self.assertEqual(comparison["stage_comparison"]["macro"]["control_ticks"],3650000)
            self.assertEqual(comparison["stage_comparison"]["macro"]["candidate_ticks"],3200000)
            self.assertEqual(comparison["prediction_evidence"],"NONE")

    def test_actual_v29_if_available(self):
        path=Path("/Volumes/NVM/Tensor64-Private/working/neural-life-v29-neural-layout-physical-20261024")
        if not path.is_dir():
            self.skipTest("private physical captures not mounted")
        run=analyze_capture(path,"2_group4")
        self.assertEqual(run["source_rom_sha256"],
            "5f69012857347280e7b8bc12ca0db84bc6fc45b710fb9d5da03b881060cecf66")
        self.assertEqual(run["cpu_split"]["mote_active_list"],1)
        self.assertEqual(run["geometry"]["screen_bytes"],491520)
        comparison=compare_physical_arms(path,"1_control","2_group4")
        self.assertGreater(comparison["display_iterations_per_second"]["gain_pct"],2)
        self.assertLess(comparison["stage_comparison"]["macro"]["delta_pct"],-4)
        self.assertEqual(comparison["prediction_evidence"],"NONE")

    def test_actual_v27_if_available(self):
        path=Path("/Volumes/NVM/Tensor64-Private/working/neural-life-v27-480i-physical-20261024")
        if not path.is_dir():
            self.skipTest("private physical captures not mounted")
        r=analyze_capture(path,"4_pipeline")
        self.assertEqual(r["geometry"]["screen_bytes"],491520)
        self.assertEqual(r["source_rom_sha256"],
                         "1986757592defac98792a48cb8a1a90e9502b167087f9706013cf751b5b54e08")
        self.assertEqual(r["pipeline_samples"],9)
        self.assertEqual(r["pipeline"]["stage_window_medians_ticks_per_tile"]["prepare"],13410)
        self.assertAlmostEqual(r["pipeline"]["window_explained_fraction"],.9644115508659421)


if __name__=="__main__":
    unittest.main()
