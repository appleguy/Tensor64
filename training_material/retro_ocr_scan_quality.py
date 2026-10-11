#!/usr/bin/env python3
"""Deterministic, private page-render geometry and duplicate-candidate survey.

Only verified issue metadata from completed SHA-256 sources is admitted.
Five fixed page ordinals per issue, NOT a full-page completeness proof.
Hashes and image statistics are evidence for review, never proof of identity.
No OCR, network, writes to originals, or model loading.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

from retro_ocr_pipeline import extract_image, load_jsonl, save_json, save_jsonl, sha256


def pages_for_issue(page_count, samples=5):
    if not 1 <= page_count <= 1500 or not 2 <= samples <= 10:
        raise ValueError("unsupported page count or sampling rate")
    return sorted({1 + round((page_count - 1) * i / (samples - 1)) for i in range(samples)})


def bit_hash(gray):
    from PIL import Image
    sample = gray.resize((9,8), Image.Resampling.LANCZOS)
    pixels=list(sample.getdata())
    bits=0
    for y in range(8):
        for x in range(8):
            bits=(bits << 1)|int(pixels[y*9+x] > pixels[y*9+x+1])
    return f"{bits:016x}"


def page_stats(image):
    from PIL import Image, ImageOps, ImageStat
    with Image.open(image) as im:
        if im.width * im.height > 80_000_000:
            raise ValueError("decoded image exceeds 80M pixels")
        im.load()
        oriented=ImageOps.exif_transpose(im)
        geometry=[oriented.width,oriented.height]
        if min(geometry) <= 32:
            raise ValueError("implausible page geometry")
        oriented.thumbnail((900,900))
        gray=oriented.convert("L")
        stat=ImageStat.Stat(gray)
        h=gray.histogram()
        total=sum(h)
        probs=[v/total for v in h if v]
        entropy=-sum(v*math.log2(v) for v in probs)
        pixels=list(gray.resize((64,64),Image.Resampling.BILINEAR).getdata())
        adjacent=sum(abs(pixels[j]-pixels[j-1]) for j in range(1,len(pixels))
                     if j%64!=0)/(4096-64)
        return {
            "source_image_geometry_px":geometry,
            "dhash64":bit_hash(gray),
            "gray_mean":round(stat.mean[0],3),
            "gray_stddev":round(stat.stddev[0],3),
            "gray_entropy_bits":round(entropy,3),
            "mean_horizontal_gradient":round(adjacent,3),
            "scaled_image_geometry_px":[gray.width,gray.height],
        }


def ham_hex(a,b):
    return (int(a,16)^int(b,16)).bit_count()


def survey(root, audits, run_id, samples, max_sources=0):
    issues=[]
    for audit in audits:
        issues.extend(load_jsonl(root/"derived_ocr"/"runs"/audit/"issues.jsonl"))
    if len({row["source_id"] for row in issues})!=len(issues):
        raise ValueError("duplicate issue identity across ledgers")
    issues=sorted(issues,key=lambda x:x["source_id"])
    if max_sources:
        issues=issues[:max_sources]
    dest=root/"derived_ocr"/"runs"/run_id
    dest.mkdir(parents=True,exist_ok=False)
    render_rows=[]
    source_errors=[]
    verified=0
    started=time.monotonic()
    for i,issue in enumerate(issues,1):
        source=root/"raw"/issue["raw_relative"]
        if not issue.get("page_count") or issue["errors"] or source.is_symlink():
            source_errors.append({"source_id":issue["source_id"],"reason":"bad issue metadata or symlink"})
            continue
        before=source.stat()
        digest=sha256(source)
        after=source.stat()
        if digest != issue["sha256"] or before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size or before.st_ino != after.st_ino:
            raise ValueError("source changed or SHA mismatch, abort whole survey")
        verified+=1
        print(f"source {i}/{len(issues)} {issue['source_id']}",flush=True)
        for ordinal in pages_for_issue(issue["page_count"],samples):
            ident=issue["source_id"]+"@"+issue["sha256"][:16]+":p"+str(ordinal).zfill(4)
            item={"page_id":ident,"source_id":issue["source_id"],"source_sha256":issue["sha256"],
                  "page_ordinal_1based":ordinal,"source_page_count":issue["page_count"],
                  "container":issue["container"],"publication":issue["publication"],
                  "cover_date":issue["cover_date"],"rights":"not_cleared"}
            try:
                with tempfile.TemporaryDirectory(prefix="t64-retro-scanq-") as td:
                    path=extract_image(root,issue,ordinal,Path(td))
                    item["page_stats"]=page_stats(path)
                item["status"]="ok"
            except Exception as exc:
                item["status"]="failed"
                item["error"]=type(exc).__name__+": "+str(exc)[:150]
            render_rows.append(item)
    ok=[x for x in render_rows if x["status"]=="ok"]
    candidates=[]
    by_issue=defaultdict(list)
    for row in ok:
        by_issue[row["source_id"]].append(row)
    for source_id,rows in by_issue.items():
        for i,left in enumerate(rows):
            for right in rows[i+1:]:
                a,b=left["page_stats"],right["page_stats"]
                distance=ham_hex(a["dhash64"],b["dhash64"])
                if distance <= 6:
                    candidates.append({
                        "page_id_a":left["page_id"],"page_id_b":right["page_id"],
                        "source_id":source_id,"dhash_hamming_distance":distance,
                        "geometry_a_px":a["source_image_geometry_px"],
                        "geometry_b_px":b["source_image_geometry_px"],
                        "identical_visual_pages":"unverified",
                        "requires_human_check":True,
                    })
    candidates.sort(key=lambda x:(x["dhash_hamming_distance"],x["source_id"]))
    bysource=Counter(x["source_id"] for x in ok)
    failures=[{"page_id":x["page_id"],"error":x.get("error")} for x in render_rows if x["status"]!="ok"]
    result={
        "schema":"t64-retro-sampled-page-quality-v1",
        "run":run_id,"source_audit_runs":audits,
        "sources_requested":len(issues),"sources_sha256_verified":verified,
        "pages_sampled":len(render_rows),"pages_rendered":len(ok),
        "page_render_failures":failures,"source_failures":source_errors,
        "sampled_ordinals_per_issue":samples,
        "low_contrast_candidate_count":sum(x["page_stats"]["gray_stddev"]<16 for x in ok),
        "low_detail_candidate_count":sum(x["page_stats"]["gray_entropy_bits"]<3.2 for x in ok),
        "possible_within_issue_duplicate_pairs":len(candidates),
        "hours_elapsed":round((time.monotonic()-started)/3600,3),
        "review_limitations":"Sampled only. dhash alone cannot prove duplicate, completeness, printed numbering or OCR legibility.",
        "visual_review":"required","training_rights":"not_cleared",
    }
    save_jsonl(dest/"sampled_quality_pages.jsonl",render_rows)
    save_jsonl(dest/"possible_duplicate_pages.jsonl",candidates)
    save_json(dest/"sampled_quality_summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--source-runs",nargs="+",required=True)
    ap.add_argument("--run-id",required=True)
    ap.add_argument("--samples",type=int,default=5)
    ap.add_argument("--max-sources",type=int,default=0)
    args=ap.parse_args()
    survey(args.private_root.resolve(),args.source_runs,args.run_id,args.samples,args.max_sources)


if __name__=="__main__":
    main()
