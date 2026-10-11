#!/usr/bin/env python3
"""Offline, private source-page review packet with editable-reference skeleton.

The generated HTML contains copyrighted OCR and JPEG previews. It MUST remain
in the private derived_ocr namespace, never Git, hosting, or model training.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import tempfile

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, save_jsonl


def render(root, issue, page, target):
    from PIL import Image, ImageOps
    with tempfile.TemporaryDirectory(prefix="t64-mag-review-") as tmp:
        src=extract_image(root,issue,page,Path(tmp))
        with Image.open(src) as image:
            image.load()
            image=ImageOps.exif_transpose(image)
            image.thumbnail((1400,1400))
            image.convert("RGB").save(target,"JPEG",quality=85,optimize=True)
    return target.stat().st_size


def review(root,audit_run,packet_run):
    issues={r["sha256"]:r for r in load_jsonl(root/"derived_ocr"/"runs"/audit_run/"issues.jsonl")}
    run=root/"derived_ocr"/"runs"/packet_run
    pages=load_jsonl(run/"interior_packet.jsonl")
    work=run/"review_packet"
    work.mkdir(parents=True,exist_ok=False)
    css="""body{font:15px system-ui,-apple-system,sans-serif;margin:2em;background:#fafaf9;color:#252520}
      h1{font-size:1.5rem} a{color:#12528b} .pair{display:grid;grid-template-columns:minmax(300px,1fr)
      minmax(280px,1fr);gap:16px}img{width:100%;max-height:86vh;object-fit:contain;object-position:top;
      background:#eee;border:1px solid #aaa}pre{white-space:pre-wrap;word-wrap:break-word;
      background:white;padding:12px;border:1px solid #ddd;max-height:420px;overflow:auto}
      small{color:#555} .warning{padding:10px;border:1px solid #c77;background:#fff3e4}
      @media(max-width:900px){.pair{display:block}}"""
    refs=[];nav=[];n=0
    for p in pages:
        issue=issues[p["source_sha256"]]
        token=p["source_sha256"][:16]+"_p"+str(p["ordinal_1based"]).zfill(4)
        image=work/(token+".jpg")
        page_file=work/(token+".html")
        size=render(root,issue,p["ordinal_1based"],image)
        ocr={}
        for engine in ("tesseract1800","rapidocr1800"):
            artifact=root/"derived_ocr"/issue["sha256"]/"ocr"/(
                "p"+str(p["ordinal_1based"]).zfill(4)+"-"+engine+".json")
            if artifact.exists():
                row=json.loads(artifact.read_text())
                if row["page_id"]!=p["page_id"]:
                    raise ValueError("OCR page mismatch")
                ocr[engine]=row["text"]
        title=p["source_id"]+" page file-ordinal "+str(p["ordinal_1based"])
        blocks="".join("<h2>"+html.escape(k)+" (unverified)</h2><pre>"+html.escape(v)+"</pre>"
                       for k,v in ocr.items())
        markup=f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{css}</style></head><body><p><a href="index.html">← All pages</a></p>
<h1>{html.escape(title)}</h1>
<p><small>Source SHA-256: {html.escape(p["source_sha256"])}. Original issue date: {html.escape(p["cover_date"])}.
Physical page ordinal, not verified printed page. Preview is not OCR gold.</small></p>
<p class="warning">PRIVATE RESEARCH ONLY. Scan rights not cleared for training or publication.
Verify code glyphs, dates, layout order, ads, rumors and possible reader personal information manually.</p>
<div class="pair"><section><img src="{html.escape(image.name)}" alt="Original scanned magazine page preview"></section>
<section>{blocks}<p>Independent reviewer: confirm the visible text and reading order; record exact controller inputs.
A machine output is not human reference truth.</p></section></div></body></html>"""
        page_file.write_text(markup,encoding="utf8")
        nav.append(f'<li><a href="{html.escape(page_file.name)}">{html.escape(title)}</a></li>')
        refs.append({
            "page_id":p["page_id"],"source_sha256":p["source_sha256"],
            "source_id":p["source_id"],"ordinal_1based":p["ordinal_1based"],
            "status":"unreviewed","reviewer":None,"reviewed_at":None,
            "reviewed_page_type":None,"human_reference_text":None,
            "exact_cheat_codes":[],"reviewed_reading_order":None,
            "personal_data_checked":False,"right_to_train":False,
            "image_preview_sha256":None,
        })
        n+=1
    index=f"""<!doctype html><html><head><meta charset="utf-8"><title>Private Retro Magazine Review</title>
<style>{css}</style></head><body><h1>Tensor64: private magazine page review</h1>
<p class="warning">Private copyright-restricted source scans. Never share this folder publicly or use it in training.</p>
<p>{n} review pages. Each has an original-derived preview and two machine OCR streams.
All pages currently lack independent human-reviewed references.</p><ol>{''.join(nav)}</ol>
<p>To establish ground truth, use <code>human_reference_template.jsonl</code> as the review assignment,
fill the exact transcribed reference and required audit fields, and run the strict OCR evaluator.
Do not label OCR output itself as independent reference.</p></body></html>"""
    (work/"index.html").write_text(index,encoding="utf8")
    save_jsonl(work/"human_reference_template.jsonl",refs)
    save_json(work/"packet_meta.json",{"schema":"t64-retro-review-packet-v1",
        "pages":n,"human_verified":0,"private_only":True,
        "rights":"not_cleared","review_entrypoint":str(work/"index.html")})
    print(json.dumps({"review_html":str(work/"index.html"),"pages":n,"human_verified":0}))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",required=True,type=Path)
    ap.add_argument("--audit-run",required=True)
    ap.add_argument("--packet-run",required=True)
    args=ap.parse_args()
    review(args.private_root.resolve(),args.audit_run,args.packet_run)


if __name__=="__main__":
    main()
