#!/usr/bin/env python3
"""Append-only clarification for an overly broad I09 colophon metadata field.

Never alters original ADR-030 records. The corrected interpretation is:
colophon present = true ONLY when a sampled credit page was detected;
otherwise presence is UNKNOWN, not false or true.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
from retro_ocr_pipeline import save_json

def correct(root, cli, run_id):
    previous=root/"derived_ocr"/"runs"/"20261011_i09_zarchive_roi_sources"
    receipts=sorted(previous.glob("receipt_*.json"))
    if len(receipts)!=9:
        raise ValueError("original source evidence receipts missing")
    out=root/"derived_ocr"/"runs"/run_id
    out.mkdir(parents=True,exist_ok=True)
    changes=[]
    for path in receipts:
        prior=json.loads(path.read_text())
        prior_fields=json.loads((previous/("source_"+prior["source_sha256"]+".json")).read_text())
        if prior_fields["digitizer_colophon_candidates"]>0:
            continue
        assert prior_fields["source_physical_page_count_includes_archive_colophon"] is True
        sha=prior["source_sha256"]
        change={
            "schema":"t64-retro-source-colophon-clarification-v1",
            "source_id":prior["source_id"],"source_sha256":sha,
            "corrects_original_zarchive_record_id":prior["record_id"],
            "field_corrected":"source_physical_page_count_includes_archive_colophon",
            "incorrect_prior_value":True,
            "corrected_value":None,
            "reason":"No sampled NP-style credit marker; presence of another style is unverified.",
            "candidate_count_observed":0,
            "source_sha_and_size_unchanged":True,
            "training_rights":"not_cleared",
        }
        change_file=out/("clarification_"+sha+".json")
        receipt=out/("receipt_"+sha+".json")
        if receipt.exists():
            recorded=json.loads(receipt.read_text())
            if recorded["source_sha256"]!=sha:
                raise ValueError("clarification receipt mismatch")
            changes.append(recorded)
            continue
        if not change_file.exists():
            save_json(change_file,change)
        completed=subprocess.run([
            str(cli),"create","--root",str(root/"zarchive_ocr"/"metadata"),
            "--producer","tensor64_retro_ocr",
            "--kind","retro_original_source_colophon_metadata_clarification",
            "--namespace","tensor64.retro_magazine.original.sha256",
            "--key",sha,
            "--author-type","tool","--author-name","tensor64-retro-ocr",
            "--author-version","i09-clarification",
            "--fields-file",str(change_file)],capture_output=True,text=True,check=True,timeout=45)
        output=json.loads(completed.stdout)
        result={"source_sha256":sha,"record_id":output["record_id"],
                "corrects":prior["record_id"],"source_id":prior["source_id"]}
        save_json(receipt,result)
        changes.append(result)
        print(prior["source_id"]+" corrected by "+output["record_id"],flush=True)
    summary={"schema":"t64-retro-source-colophon-clarification-v1",
             "incorrect_prior_true_fields_corrected_to_unknown":len(changes),
             "original_records_immutable":True,"rights":"not_cleared"}
    p=out/"summary.json"
    if not p.exists():
        save_json(p,summary)
    elif json.loads(p.read_text())!=summary:
        raise ValueError("clarification summary conflict")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private-root",type=Path,required=True)
    ap.add_argument("--cli",type=Path,required=True)
    ap.add_argument("--run-id",required=True)
    a=ap.parse_args()
    correct(a.private_root.resolve(),a.cli,a.run_id)
