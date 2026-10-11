#!/usr/bin/env python3
"""Source-bound printed-folio alignment hypotheses from direct visual inspection.

Never equate PDF page ordinal and printed folio. Inferred offsets remain
unverified, including when two image observations agree.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
from retro_ocr_pipeline import load_jsonl,save_json,save_jsonl


def align(root,roi_run,observations_run,out_run):
    observations=load_jsonl(root/"derived_ocr"/"runs"/observations_run/
                            "assistant_visual_observations_seed.jsonl")
    refs=load_jsonl(root/"derived_ocr"/"runs"/roi_run/"roi_reference_assignments.jsonl")
    bypage={(r["source_id"],r["physical_page_ordinal_1based"]):r for r in refs}
    evidence=[]
    byissue=defaultdict(list)
    for row in observations:
        key=row["source_id"],row["page_ordinal_1based"]
        roi=bypage.get(key)
        if roi is None or row["independent_human_reference"] is not False:
            continue
        printed=row.get("printed_page")
        if printed is None:
            continue
        if type(printed) is not int or printed < 1:
            raise ValueError("printed folio not an integer")
        offset=row["page_ordinal_1based"]-printed
        item={
            "source_id":row["source_id"],
            "source_sha256":roi["source_sha256"],
            "page_id":roi["page_id"],"region_id":roi["region_id"],
            "physical_ordinal":row["page_ordinal_1based"],
            "visually_read_printed_folio":printed,
            "page_offset_candidate":offset,
            "observer":"assistant_visual_inspection",
            "human_folio_verified":False,
            "source_scan_rights":"not_cleared",
        }
        evidence.append(item)
        byissue[row["source_id"]].append(item)
    alignment=[]
    for issue,anchors in sorted(byissue.items()):
        offsets={a["page_offset_candidate"] for a in anchors}
        alignment.append({
            "source_id":issue,"source_sha256":anchors[0]["source_sha256"],
            "anchor_count":len(anchors),
            "known_anchor_ids":[a["page_id"] for a in anchors],
            "offset_hypothesis":next(iter(offsets)) if len(offsets)==1 else None,
            "offset_consistent":len(offsets)==1,
            "bulk_offset_suggestion_only":len(anchors)>=2 and len(offsets)==1,
            "bulk_alignment_applied":False,
            "human_verified":False,
            "rights":"not_cleared",
        })
    out=root/"derived_ocr"/"runs"/out_run
    if out.exists():
        raise ValueError("create-only folio run")
    out.mkdir(parents=True)
    save_jsonl(out/"printed_folio_anchors.jsonl",evidence)
    save_jsonl(out/"issue_offset_hypotheses.jsonl",alignment)
    summary={
        "schema":"t64-retro-printed-folio-candidates-v1",
        "visually_observed_folios":len(evidence),
        "issues_with_anchor_evidence":len(alignment),
        "issues_with_two_or_more_consistent_anchors":sum(
            row["bulk_offset_suggestion_only"] for row in alignment),
        "auto_aligned_pages":0,"human_verified_folios":0,
        "note":"File ordinals and printed folios remain separate until independent review",
    }
    save_json(out/"folio_summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--private-root",type=Path,required=True)
    p.add_argument("--output-run",required=True)
    args=p.parse_args()
    align(args.private_root.resolve(),"20261011_i09_independent_roi01",
          "20261011_i06_sega01",args.output_run)
