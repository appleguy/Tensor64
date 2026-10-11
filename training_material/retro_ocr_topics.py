#!/usr/bin/env python3
"""Candidate-only historical term citations from matched private magazine OCR.

Emits taxonomy labels and source-bound page-region coordinates, not source text.
Never upgrades magazine claims into verified facts, training, or benchmark gold.
"""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
import re

from retro_ocr_pipeline import load_jsonl, save_json, save_jsonl

TERM_PATTERNS={
    "hardware.nintendo64":r"\b(?:nintendo\s*64|n64|ultra\s*64)\b",
    "hardware.saturn":r"\b(?:sega\s+saturn|saturn)\b",
    "hardware.dreamcast":r"\bdreamcast\b",
    "hardware.playstation":r"\b(?:playstation|play\s+station|psx|ps2)\b",
    "hardware.gamecube":r"\b(?:gamecube|game\s+cube)\b",
    "hardware.gameboy_advance":r"\b(?:game\s+boy\s+advance|gba)\b",
    "game.sonic":r"\bsonic\b",
    "game.mario":r"\bmario\b",
    "game.zelda":r"\bzelda\b",
    "game.pokemon":r"\bpok[eé]mon\b",
    "genre.reviews":r"\b(?:review|verdict|score|rating)\b",
    "genre.preview":r"\b(?:preview|upcoming|first\s+look)\b",
    "genre.cheats":r"\b(?:cheats|cheat\s+codes|passwords|walkthrough|secret\s+codes)\b",
    "genre.advertising":r"\b(?:advertisement|subscription|order\s+now)\b",
    "claim.uncertain":r"\b(?:rumou?r|reportedly|unconfirmed|allegedly)\b",
    "context.platform_comparison":r"\b(?:vs\.?|versus|compared|rival)\b",
}


def spans(words):
    indices=[]; cursor=0
    for word in words:
        text=word["text"]
        indices.append((cursor,cursor+len(text),word["box_xywh"]))
        cursor+=len(text)+1
    return indices


def proposals(root,packet_run):
    folder=root/"derived_ocr"/"runs"/packet_run
    packet=load_jsonl(folder/"interior_packet.jsonl")
    out=[]
    for p in packet:
        target=root/"derived_ocr"/p["source_sha256"]/"ocr"/(
            "p"+str(p["ordinal_1based"]).zfill(4)+"-tesseract1800.json"
        )
        if not target.exists():
            continue
        o=json.loads(target.read_text())
        if o["source_sha256"]!=p["source_sha256"] or o["page_id"]!=p["page_id"]:
            raise ValueError("source/page crosswire")
        words=o["words"]
        spanmap=spans(words)
        for label,pattern in TERM_PATTERNS.items():
            matches=list(re.finditer(pattern,o["text"],re.I))
            # Cap repeated generic terms to avoid huge redundant candidate sets.
            for m in matches[:5]:
                boxes=[b for start,end,b in spanmap if end>m.start() and start<m.end()]
                if not boxes:
                    continue
                xywh=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                      max(b[0]+b[2] for b in boxes),max(b[1]+b[3] for b in boxes)]
                xywh=[xywh[0],xywh[1],xywh[2]-xywh[0],xywh[3]-xywh[1]]
                out.append({
                    "schema":"t64-retro-region-proposal-v1",
                    "source_id":p["source_id"],"source_sha256":p["source_sha256"],
                    "page_id":p["page_id"],"ordinal_1based":p["ordinal_1based"],
                    "publication":p["publication"],"cover_date":p["cover_date"],
                    "taxonomy_tag":label,"region_xywh":xywh,
                    "image_geometry_px":o["geometry"]["ocr_geometry"],
                    "render_sha256":o["geometry"]["render_sha256"],
                    "ocr_engine":"tesseract1800",
                    "source_interpretation":"independently_unverified_magazine_OCR",
                    "ad_or_editorial":"unreviewed",
                    "historical_fact_status":"unverified",
                    "rights":"not_cleared",
                    "may_train":False,
                })
    save_jsonl(folder/"region_topic_proposals.jsonl",out)
    counts=collections.Counter(r["taxonomy_tag"] for r in out)
    summary={
        "schema":"t64-retro-region-topic-summary-v1",
        "region_proposals":len(out),
        "source_pages_with_proposals":len({r["page_id"] for r in out}),
        "tag_counts":dict(counts),
        "verified_historical_facts":0,
        "evaluated_training_samples":0,
        "needs_editorial_and_pii_review":True,
        "rights":"not_cleared",
    }
    save_json(folder/"region_topic_summary.json",summary)
    print(json.dumps(summary,indent=2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",required=True,type=Path)
    ap.add_argument("--packet-run",required=True)
    args=ap.parse_args()
    proposals(args.private_root.resolve(),args.packet_run)


if __name__=="__main__":
    main()
