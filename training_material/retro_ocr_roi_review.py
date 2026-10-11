#!/usr/bin/env python3
"""Private, independently transcribable magazine ROI challenge packet.

Crops derive from reverified originals, not OCR; engine suggestions are in
hidden HTML sections. Reviewers write references from pixels FIRST. No
human-gold, rights, release, or factual-status promotion occurs automatically.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import tempfile
from PIL import Image, ImageOps

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, save_jsonl, sha256

# Normalized bounds x0,y0,x1,y1. All are source-image ROI hypotheses.
# Fixed challenge set spans eras, layouts, ad/editorial separations, printed
# page numbering, screenshots and score typography. No arbitrary page text.
SELECTION=(
 ("nintendo_power:issue_001",27,(.06,.015,.94,.215),"ornate_zelda_title"),
 ("nintendo_power:issue_097",45,(.30,.06,.92,.23),"boss_tactics_small_body"),
 ("nintendo_power:issue_115",83,(.47,.01,.97,.31),"sports_ad_headline"),
 ("electronic_gaming_monthly:issue_039",47,(.47,.075,.94,.42),"advertising_critic_quotes"),
 ("electronic_gaming_monthly:issue_039",145,(.32,.85,.97,.985),"game_fact_file"),
 ("gamepro:issue_086",24,(.04,.06,.94,.36),"unclassified_games_page"),
 ("official_dreamcast_us:issue_001",30,(.04,.10,.82,.36),"project_ares_preview"),
 ("official_dreamcast_us:issue_001",89,(.51,.08,.98,.37),"hydro_thunder_review"),
 ("official_dreamcast_us:issue_007",30,(.07,.84,.91,.975),"half_life_advertised_date"),
 ("sega_saturn_magazine:issue_002",24,(.32,.10,.96,.30),"horde_preview"),
 ("sega_saturn_magazine:issue_002",71,(.65,.77,.97,.98),"virtua_cop_rating"),
 ("sega_saturn_magazine:issue_019",72,(.05,.04,.62,.34),"torico_review_title"),
)


def name_of(source_id, ordinal, label):
    return source_id.replace(":","_")+"_p"+str(ordinal).zfill(4)+"_"+label


def verified_input(root, issue):
    p=root/"raw"/issue["raw_relative"]
    if not p.is_file() or p.is_symlink():
        raise ValueError("original absent or unsafe")
    before=p.stat()
    actual=sha256(p)
    after=p.stat()
    if actual!=issue["sha256"] or actual!=issue["sha256"] or (
        before.st_mtime_ns,before.st_ino,before.st_size)!=(
        after.st_mtime_ns,after.st_ino,after.st_size):
        raise ValueError("original content changed")
    return p


def normalize_image(root, issue, page, work):
    source=extract_image(root,issue,page,work)
    with Image.open(source) as image:
        image.load()
        oriented=ImageOps.exif_transpose(image)
        oriented.thumbnail((1800,1800))
        rgb=oriented.convert("RGB")
        target=work/"normalized.png"
        rgb.save(target)
        return rgb,sha256(target)


def engine_region(artifact, bounds):
    geom=artifact["geometry"]["ocr_geometry"]
    w,h=geom
    x0,y0,x1,y1=bounds
    xmin,ymin,xmax,ymax=x0*w,y0*h,x1*w,y1*h
    regions=artifact.get("words",artifact.get("regions",[]))
    words=[]
    for row in regions:
        if "box_xywh" in row:
            left,top,ww,hh=row["box_xywh"]
            cx,cy=left+ww/2,top+hh/2
        else:
            cx=sum(x for x,y in row["quad_xy"])/len(row["quad_xy"])
            cy=sum(y for x,y in row["quad_xy"])/len(row["quad_xy"])
        if xmin<=cx<xmax and ymin<=cy<ymax:
            words.append(row["text"])
    return " ".join(words)


def build(root, audits, packet_runs, run_id):
    issues={}
    for audit in audits:
        for issue in load_jsonl(root/"derived_ocr"/"runs"/audit/"issues.jsonl"):
            if issue["source_id"] in issues:
                raise ValueError("colliding source identities")
            issues[issue["source_id"]]=issue
    allowed={}
    for run in packet_runs:
        for p in load_jsonl(root/"derived_ocr"/"runs"/run/"interior_packet.jsonl"):
            key=p["source_id"],p["ordinal_1based"]
            if key in allowed:
                raise ValueError("colliding page identity")
            allowed[key]=p
    out=root/"derived_ocr"/"runs"/run_id
    if out.exists():
        raise ValueError("create only: output run already exists")
    out.mkdir(parents=True,exist_ok=False)
    imgdir=out/"crops"
    imgdir.mkdir()
    verified=set()
    rows=[]
    cards=[]
    for source_id,page,bounds,label in SELECTION:
        issue=issues.get(source_id)
        p=allowed.get((source_id,page))
        if not issue or not p or p["source_sha256"]!=issue["sha256"]:
            raise ValueError("ROI not linked to verified original/packet")
        if issue["cover_date"] > "2002-09":
            raise ValueError("outside Ultra historical cutoff")
        if issue["sha256"] not in verified:
            verified_input(root,issue)
            verified.add(issue["sha256"])
        with tempfile.TemporaryDirectory(prefix="t64-retro-roi-") as td:
            rgb,render_sha=normalize_image(root,issue,page,Path(td))
            w,h=rgb.size
            box=(int(bounds[0]*w),int(bounds[1]*h),int(bounds[2]*w),int(bounds[3]*h))
            if box[2]-box[0]<100 or box[3]-box[1]<60:
                raise ValueError("ROI is too small")
            crop=rgb.crop(box)
            image=imgdir/(name_of(source_id,page,label)+".png")
            crop.save(image)
        candidates={}
        for engine in ("tesseract1800","rapidocr1800"):
            artifact_path=root/"derived_ocr"/issue["sha256"]/"ocr"/(
                "p"+str(page).zfill(4)+"-"+engine+".json")
            artifact=json.loads(artifact_path.read_text())
            if artifact["page_id"]!=p["page_id"] or artifact["source_sha256"]!=issue["sha256"]:
                raise ValueError("OCR provenance mismatch")
            # Stronger than geometry-only: exact PNG input byte hash must match
            # the previously frozen I06 shared-raster OCR input.
            if artifact["geometry"]["ocr_geometry"]!=[w,h]:
                raise ValueError("ROI canvas differs from matched-raster OCR")
            if artifact["geometry"]["render_sha256"]!=render_sha:
                raise ValueError("ROI page raster differs byte-for-byte from matched OCR input")
            candidates[engine]=engine_region(artifact,bounds)
        row={
            "schema":"t64-retro-independent-roi-reference-v1",
            "region_id":name_of(source_id,page,label),
            "page_id":p["page_id"],"source_id":source_id,
            "source_sha256":issue["sha256"],"source_bytes":issue["byte_length"],
            "cover_date":issue["cover_date"],"physical_page_ordinal_1based":page,
            "printed_folio":None,
            "roi_normalized":list(bounds),"roi_xyxy_px":list(box),
            "page_geometry_px":[w,h],"render_png_sha256":render_sha,
            "region_png_sha256":sha256(image),
            "region_image_relative":image.relative_to(out).as_posix(),
            "review_topic":label,"review_status":"pending_independent_transcription",
            "reviewer":None,"reviewed_at":None,
            "human_reference_text":None,"independent_second_pass":None,
            "reading_order_reviewed":False,"personal_data_checked":False,
            "right_to_train":False,"training_rights":"not_cleared",
        }
        rows.append(row)
        suggestions="".join(
            "<details><summary>"+html.escape(eng)+" suggestion, not gold</summary><pre>"+
            html.escape(txt)+"</pre></details>" for eng,txt in candidates.items())
        cards.append("<article><h2>"+html.escape(label)+"</h2><p><code>"+
            html.escape(source_id)+" #"+str(page)+"</code></p><img src='"+
            html.escape(row["region_image_relative"])+"'><p>"+
            "First transcribe directly from the picture, preserve case, punctuation, glyphs, and scan errors. "+
            "Only THEN inspect the machine suggestions.</p>"+suggestions+"</article>")
    save_jsonl(out/"roi_reference_assignments.jsonl",rows)
    css="body{font:15px system-ui;margin:28px auto;max-width:1200px;color:#222;background:#fafafa}article{padding:24px;border:1px solid #ddd;margin-bottom:32px;background:#fff}img{max-width:100%;border:1px solid #bbb}pre{white-space:pre-wrap;overflow-wrap:anywhere}h2{font-size:1.15rem}"
    (out/"roi_review.html").write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Private OCR ROI Review</title><style>"+
        css+"</style></head><body><h1>Independent retro OCR region review</h1>"+
        "<p>Private, rights not cleared. These are 12 source-bound cropped regions. "+
        "Never copy magazine text to Git. No region has human reference gold.</p>"+
        "".join(cards)+"</body></html>",encoding="utf8")
    save_json(out/"roi_summary.json",{
        "schema":"t64-retro-independent-roi-reference-v1",
        "regions":len(rows),"sources_sha256_reverified":len(verified),
        "different_pages":len({r["page_id"] for r in rows}),
        "human_gold_regions":0,"roi_transcription_status":"awaiting independent reviewer",
        "all_image_crops_private":True,"training_rights":"not_cleared",
        "index_file":"roi_review.html"})
    print(json.dumps({"run":run_id,"regions":len(rows),
                      "source_hashes_reverified":len(verified),
                      "review_html":str(out/"roi_review.html")},indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--run-id",required=True)
    args=ap.parse_args()
    build(args.private_root.resolve(),("20261011T1644Z_audit3","20261011_i06_sega01"),
          ("20261011_i06_interior01","20261011_i06_sega01"),args.run_id)
