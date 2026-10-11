#!/usr/bin/env python3
"""Score matched OCR region text only against independently verified human gold.

No model output is accepted as human reference. No evaluation metrics are
published for pending, unhashed, or unsafely reviewed regions.
"""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
from retro_ocr_eval import error_rates
from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl, sha256
from retro_ocr_roi_review import engine_region

ENGINES=("tesseract1800","rapidocr1800")


def gold_region(reference, assigned):
    if reference.get("region_id")!=assigned["region_id"]:
        raise ValueError("reviewer region ID mismatch")
    for k in ("page_id","source_sha256","region_png_sha256","render_png_sha256"):
        if reference.get(k)!=assigned[k]:
            raise ValueError("reference mismatched "+k)
    if reference.get("review_status")!="human_verified":
        raise ValueError("not independently reviewed")
    if reference.get("review_method")!="blind_from_original_image":
        raise ValueError("review method does not establish blind-from-image reference")
    if not reference.get("reviewer") or not reference.get("reviewed_at"):
        raise ValueError("reviewer attribution incomplete")
    if reference.get("personal_data_checked") is not True:
        raise ValueError("personal data check needed")
    if reference.get("right_to_train") is not False:
        raise ValueError("OCR review is not a training license")
    text=reference.get("human_reference_text")
    if not isinstance(text,str) or not text.strip():
        raise ValueError("human text missing")
    if assigned["review_status"]!="pending_independent_transcription":
        raise ValueError("unexpected submitted assignment state")
    return text


def evaluate(root, packet_run, gold_file, output_run):
    packet=root/"derived_ocr"/"runs"/packet_run
    assignments=load_jsonl(packet/"roi_reference_assignments.jsonl")
    byid={r["region_id"]:r for r in assignments}
    if len(byid)!=len(assignments):
        raise ValueError("duplicate assigned region")
    gold=load_jsonl(gold_file)
    if not gold:
        raise ValueError("no independently human-reviewed ROI references")
    dest=root/"derived_ocr"/"runs"/output_run
    if dest.exists():
        raise ValueError("output already exists")
    rows=[]
    used=set()
    for ref in gold:
        region=byid.get(ref.get("region_id"))
        if not region:
            raise ValueError("unknown reviewed region")
        if ref["region_id"] in used:
            raise ValueError("duplicate gold")
        used.add(ref["region_id"])
        text=gold_region(ref,region)
        relative=Path(region["region_image_relative"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe crop image path")
        crop=packet/relative
        if crop.is_symlink() or not crop.is_file() or sha256(crop)!=region["region_png_sha256"]:
            raise ValueError("reviewed crop bytes missing or changed")
        for engine in ENGINES:
            artifact=root/"derived_ocr"/region["source_sha256"]/"ocr"/(
                "p"+str(region["physical_page_ordinal_1based"]).zfill(4)+"-"+engine+".json")
            result=json.loads(artifact.read_text())
            if result["page_id"]!=region["page_id"] or result["source_sha256"]!=region["source_sha256"]:
                raise ValueError("OCR source attribution mismatch")
            if result["geometry"]["ocr_geometry"]!=region["page_geometry_px"]:
                raise ValueError("OCR/render geometry mismatch")
            if result["geometry"]["render_sha256"]!=region["render_png_sha256"]:
                raise ValueError("OCR matched-raster SHA differs from independently reviewed image")
            x0,y0,x1,y1=region["roi_xyxy_px"]
            w,h=region["page_geometry_px"]
            hypo=engine_region(result,(x0/w,y0/h,x1/w,y1/h))
            metrics=error_rates(text,hypo)
            rows.append({
                "schema":"t64-retro-region-error-rates-v1",
                "region_id":region["region_id"],
                "page_id":region["page_id"],"source_sha256":region["source_sha256"],
                "region_png_sha256":region["region_png_sha256"],
                "reviewer":ref["reviewer"],"reviewed_at":ref["reviewed_at"],
                "engine":engine,"publication":region["source_id"].split(":")[0],
                "region_topic":region["review_topic"],
                **metrics,"training_rights":"not_cleared",
            })
    if not rows:
        raise ValueError("no actual reference comparisons")
    grouped=collections.defaultdict(list)
    for row in rows:
        grouped[row["engine"]].append(row)
    stats={}
    for engine,items in grouped.items():
        nc=sum(r["reference_characters"] for r in items)
        nw=sum(r["reference_words"] for r in items)
        stats[engine]={
            "regions":len(items),
            "micro_cer":sum(r["character_errors"] for r in items)/nc,
            "micro_wer":sum(r["word_errors"] for r in items)/nw,
        }
    dest.mkdir(parents=True,exist_ok=False)
    save_jsonl(dest/"region_error_rates.jsonl",rows)
    save_json(dest/"region_error_summary.json",{
        "schema":"t64-retro-region-error-rates-v1",
        "independent_human_gold_regions":len(used),
        "engine_region_pairs":len(rows),"aggregates":stats,
        "not_full_page_accuracy":True,"rights":"not_cleared",
    })
    return stats


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--packet-run",required=True)
    ap.add_argument("--human-gold",type=Path,required=True)
    ap.add_argument("--output-run",required=True)
    a=ap.parse_args()
    print(json.dumps(evaluate(a.private_root.resolve(),a.packet_run,a.human_gold,a.output_run),indent=2))


if __name__=="__main__":
    main()
