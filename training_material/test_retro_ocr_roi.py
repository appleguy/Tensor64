"""Synthetic tests for ROI OCR scoring and independent-reference gate."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from retro_ocr_roi_review import engine_region, name_of, SELECTION
from retro_ocr_roi_eval import gold_region, evaluate


def jsonl(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


class RegionEvidenceTests(unittest.TestCase):
    def assignment(self):
        return {
            "region_id":"pub_issue_p0009_test",
            "page_id":"pub:issue@aaaaaaaaaaaaaaaa:p0009",
            "source_id":"pub:issue",
            "source_sha256":"a"*64,
            "region_png_sha256":hashlib.sha256(b"synthetic-crop").hexdigest(),
            "region_image_relative":"crops/test.png",
            "render_png_sha256":"c"*64,
            "review_status":"pending_independent_transcription",
            "physical_page_ordinal_1based":9,
            "page_geometry_px":[100,100],
            "roi_xyxy_px":[0,0,50,50],
            "review_topic":"test",
        }

    def reference(self):
        return {
            **self.assignment(),
            "review_status":"human_verified",
            "review_method":"blind_from_original_image",
            "reviewer":"Test-only person",
            "reviewed_at":"2026-10-11T17:00:00Z",
            "personal_data_checked":True,
            "right_to_train":False,
            "human_reference_text":"START A",
        }

    def test_roi_selection_unique(self):
        self.assertEqual(len(SELECTION),12)
        self.assertEqual(len({(x[0],x[1],x[3]) for x in SELECTION}),12)
        self.assertTrue(all(0<=x[2][0]<x[2][2]<=1 and 0<=x[2][1]<x[2][3]<=1
                            for x in SELECTION))

    def test_engine_geometry(self):
        tess={"geometry":{"ocr_geometry":[100,100]},
              "words":[{"box_xywh":[10,10,20,10],"text":"START"},
                       {"box_xywh":[65,10,20,10],"text":"IGNORE"}]}
        rapid={"geometry":{"ocr_geometry":[100,100]},
               "regions":[{"quad_xy":[[10,10],[30,10],[30,20],[10,20]],"text":"START"},
                          {"quad_xy":[[65,10],[85,10],[85,20],[65,20]],"text":"IGNORE"}]}
        self.assertEqual(engine_region(tess,(0,0,.5,.5)),"START")
        self.assertEqual(engine_region(rapid,(0,0,.5,.5)),"START")

    def test_reference_never_inferred_from_ocr(self):
        ref=self.reference()
        self.assertEqual(gold_region(ref,self.assignment()),"START A")
        for field,value in (
            ("review_method","inferred_from_ocr"),
            ("review_status","unreviewed"),
            ("human_reference_text"," "),
            ("personal_data_checked",False),
            ("right_to_train",True),
            ("source_sha256","d"*64),
            ("region_png_sha256","e"*64),
        ):
            altered=dict(ref,**{field:value})
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    gold_region(altered,self.assignment())

    def test_empty_gold_fails_without_outputs(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            jsonl(root/"derived_ocr/runs/roi/roi_reference_assignments.jsonl",
                  [self.assignment()])
            gold=root/"ref.jsonl"
            gold.touch()
            with self.assertRaisesRegex(ValueError,"no independently human-reviewed"):
                evaluate(root,"roi",gold,"metrics")
            self.assertFalse((root/"derived_ocr/runs/metrics").exists())

    def test_positive_synthetic_metrics(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            a=self.assignment()
            jsonl(root/"derived_ocr/runs/roi/roi_reference_assignments.jsonl",[a])
            crop=root/"derived_ocr/runs/roi/crops/test.png"
            crop.parent.mkdir(parents=True,exist_ok=True)
            crop.write_bytes(b"synthetic-crop")
            gold=root/"ref.jsonl"
            jsonl(gold,[self.reference()])
            path=root/"derived_ocr"/("a"*64)/"ocr"
            for engine in ("tesseract1800","rapidocr1800"):
                obj={"page_id":a["page_id"],"source_sha256":a["source_sha256"],
                     "geometry":{"ocr_geometry":[100,100],"render_sha256":"c"*64},
                     "words":[{"box_xywh":[5,5,20,10],"text":"START"},
                              {"box_xywh":[25,5,20,10],"text":"A"}],
                     "regions":[{"quad_xy":[[5,5],[25,5],[25,15],[5,15]],"text":"START"},
                                {"quad_xy":[[25,5],[45,5],[45,15],[25,15]],"text":"A"}]}
                jsonl(path/("p0009-"+engine+".jsonl"),[obj])
                target=path/("p0009-"+engine+".json")
                target.write_text(json.dumps(obj))
            metrics=evaluate(root,"roi",gold,"metrics")
            self.assertEqual(metrics["tesseract1800"]["micro_cer"],0)
            self.assertEqual(metrics["rapidocr1800"]["micro_wer"],0)
            self.assertTrue((root/"derived_ocr/runs/metrics/region_error_summary.json").exists())


if __name__=="__main__":
    unittest.main()
