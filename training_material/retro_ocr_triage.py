#!/usr/bin/env python3
"""Metadata-only disagreement triage for matched private OCR region artifacts.

Scores describe engine *disagreement*, not OCR accuracy. Does not export
copyrighted text, exact cheats, reader addresses or full magazine images.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import statistics

from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl


def tokens(s):
    return collections.Counter(re.findall(r"\w+(?:[-']\w+)*", s.casefold()))


def disagreement(a,b):
    x,y=tokens(a),tokens(b)
    shared=sum((x&y).values())
    union=sum((x|y).values())
    return 1-shared/union if union else 0.0


def triage(root,packet_run):
    packet=root/"derived_ocr"/"runs"/packet_run
    chosen=load_jsonl(packet/"interior_packet.jsonl")
    results=[]
    for row in chosen:
        source=row["source_sha256"]
        base=root/"derived_ocr"/source/"ocr"/(
            "p"+str(row["ordinal_1based"]).zfill(4))
        tpath=base.with_name(base.name+"-tesseract1800.json")
        rpath=base.with_name(base.name+"-rapidocr1800.json")
        if not tpath.exists() or not rpath.exists():
            results.append({"page_id":row["page_id"],"status":"missing_matched_artifact"})
            continue
        t=json.loads(tpath.read_text())
        r=json.loads(rpath.read_text())
        if t["page_id"] != row["page_id"] or r["page_id"] != row["page_id"]:
            raise ValueError("OCR page attribution mismatch")
        if t["source_sha256"] != source or r["source_sha256"] != source:
            raise ValueError("OCR source hash mismatch")
        if t["geometry"]["render_sha256"] != r["geometry"]["render_sha256"]:
            raise ValueError("different render pixels; comparison disallowed")
        lex=disagreement(t["text"],r["text"])
        tconfs=[x["confidence"] for x in t["words"] if x["confidence"]>=0]
        rconfs=[x["confidence"] for x in r["regions"]]
        # PII signals are REVIEW FLAGS ONLY; no complete private text exported.
        possible_personal=bool(re.search(r"\b(?:dear editor|write to|my address|reader mail|pen pals?)\b",
                                         t["text"]+"\n"+r["text"],re.I))
        possible_codes=bool(re.search(r"\b(?:cheats?|codes?|press|button|start|password|walkthrough)\b",
                                      t["text"]+"\n"+r["text"],re.I))
        results.append({
            "page_id":row["page_id"],"source_id":row["source_id"],
            "source_sha256":source,"page_ordinal_1based":row["ordinal_1based"],
            "publication":row["publication"],"page_type_hypothesis":row["page_type_hypothesis"],
            "status":"ok", "input_sha256":t["geometry"]["render_sha256"],
            "input_geometry_px":t["geometry"]["ocr_geometry"],
            "ocr_token_disagreement_fraction":round(lex,5),
            "tesseract_tokens":sum(tokens(t["text"]).values()),
            "rapidocr_tokens":sum(tokens(r["text"]).values()),
            "tesseract_regions":len(t["words"]), "rapidocr_regions":len(r["regions"]),
            "tesseract_confidence_mean":round(statistics.fmean(tconfs),3) if tconfs else None,
            "rapidocr_confidence_mean":round(statistics.fmean(rconfs),3) if rconfs else None,
            "possible_cheat_code_page":possible_codes,
            "possible_reader_personal_information":possible_personal,
            "human_review_needed":True,
            "cer":None,"wer":None,"layout_accuracy":None,"exact_code_accuracy":None,
            "training_rights":"not_cleared",
        })
    results.sort(key=lambda x:x.get("ocr_token_disagreement_fraction",-1),reverse=True)
    save_jsonl(packet/"matched_disagreement_triage.jsonl",results)
    usable=[x for x in results if x["status"]=="ok"]
    summary={"schema":"t64-retro-ocr-disagreement-v1",
             "pages_considered":len(results),"usable_matched_pages":len(usable),
             "mean_token_disagreement":round(statistics.fmean(x["ocr_token_disagreement_fraction"] for x in usable),5) if usable else None,
             "possible_cheat_code_pages":sum(x["possible_cheat_code_page"] for x in usable),
             "possible_reader_pii_pages":sum(x["possible_reader_personal_information"] for x in usable),
             "metric_interpretation":"model disagreement ONLY, not gold OCR accuracy",
             "requires_human_review":True,"training_rights":"not_cleared"}
    save_json(packet/"matched_disagreement_summary.json",summary)
    print(json.dumps(summary,indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--packet-run",required=True)
    args=ap.parse_args()
    triage(args.private_root.resolve(),args.packet_run)


if __name__=="__main__":
    main()
