#!/usr/bin/env python3
"""Durable, SHA-addressed z-archive evidence for verified magazine originals.

Uses the existing zarchive-record ADR-030 CLI; never modifies z-archive code,
tape, or live downloads. Keys are NAMED full source-SHA256 identifiers, not
ADR-030 content subjects. Each write has a private receipt and can be resumed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
from retro_ocr_pipeline import load_jsonl, save_json, sha256

KIND="retro_original_source_sha256_evidence"
NS="tensor64.retro_magazine.original.sha256"
SCHEMA="tensor64.retro_ocr.source_record.v1"


def verify_source(root, issue):
    path=root/"raw"/issue["raw_relative"]
    if not path.is_file() or path.is_symlink():
        raise ValueError("original path not a stable file")
    before=path.stat()
    digest=sha256(path)
    after=path.stat()
    if (before.st_mtime_ns,before.st_size,before.st_ino)!=(after.st_mtime_ns,after.st_size,after.st_ino):
        raise ValueError("original mutated during validation")
    if digest!=issue["sha256"] or before.st_size!=issue["byte_length"]:
        raise ValueError("source SHA-256 or length mismatch")
    return path


def source_fields(issue, exclusion):
    return {
        "schema":SCHEMA,"source_id":issue["source_id"],
        "source_sha256":issue["sha256"],
        "source_verified_byte_length":issue["byte_length"],
        "source_publication":issue["publication"],
        "source_issue":issue["issue_id"],
        "cover_date":issue["cover_date"],
        "source_url":issue["source_url"],
        "container":issue["container"],
        "source_file_page_count":issue["page_count"],
        "source_completed_and_rehashed":True,
        "original_content_modified":False,
        "digitizer_colophon_candidates":exclusion,
        "source_subject_semantics":"named full SHA256 (not zarchive ADR-030 content binding)",
        "source_physical_page_count_includes_archive_colophon":True if exclusion else None,
        "printed_folio_alignment":"not exhaustively reviewed",
        "document_rights":"not_cleared",
        "training_allowed":False,
    }


def record_one(cli, metadata_root, run_dir, issue, exclusion):
    token=issue["sha256"]
    receipt=run_dir/("receipt_"+token+".json")
    if receipt.exists():
        item=json.loads(receipt.read_text())
        if item["source_sha256"]!=token or not item.get("record_id"):
            raise ValueError("existing receipt cannot be trusted")
        return item
    fields=source_fields(issue,exclusion)
    fieldpath=run_dir/("source_"+token+".json")
    if fieldpath.exists():
        existing=json.loads(fieldpath.read_text())
        if existing!=fields:
            raise ValueError("stale source evidence changed")
    else:
        save_json(fieldpath,fields)
    argv=[
        str(cli),"create","--root",str(metadata_root),
        "--producer","tensor64_retro_ocr",
        "--kind",KIND,"--namespace",NS,"--key",token,
        "--author-type","tool","--author-name","tensor64-retro-ocr",
        "--author-version","i09","--fields-file",str(fieldpath)
    ]
    completed=subprocess.run(argv,capture_output=True,text=True,timeout=45,check=True)
    response=json.loads(completed.stdout)
    record=response["record"]
    if record["subject"]["key"]!=token or record["kind"]!=KIND:
        raise ValueError("z-archive record returned unexpected identity")
    result={"schema":SCHEMA,"source_id":issue["source_id"],
            "source_sha256":token,"record_id":response["record_id"],
            "record_path":response["path"],"zarchive_subject_binding":"named_sha256",
            "source_bytes":issue["byte_length"],"rights":"not_cleared"}
    save_json(receipt,result)
    return result


def run(root, audits, roi_run, temporal_run, cli, run_id):
    if not cli.is_file():
        raise ValueError("zarchive-record binary absent")
    issues={}
    for audit in audits:
        for item in load_jsonl(root/"derived_ocr"/"runs"/audit/"issues.jsonl"):
            if item["source_id"] in issues:
                raise ValueError("duplicate source identity")
            issues[item["source_id"]]=item
    page_rows=load_jsonl(root/"derived_ocr"/"runs"/roi_run/"roi_reference_assignments.jsonl")
    source_ids=sorted({x["source_id"] for x in page_rows})
    page_policy=load_jsonl(root/"derived_ocr"/"runs"/temporal_run/"page_level_temporal_admission.jsonl")
    bysource={}
    for row in page_policy:
        if row["page_role_candidate"]=="external_digitizer_credit":
            bysource[row["source_id"]]=bysource.get(row["source_id"],0)+1
    if not source_ids:
        raise ValueError("no ROI sources")
    folder=root/"derived_ocr"/"runs"/run_id
    folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for source_id in source_ids:
        issue=issues[source_id]
        if issue["cover_date"]>"2002-09" or issue["errors"] or not issue["page_count"]:
            raise ValueError("source outside historical cutoff or invalid")
        verify_source(root,issue)
        receipt=record_one(cli,root/"zarchive_ocr"/"metadata",folder,
                           issue,bysource.get(source_id,0))
        records.append(receipt)
        print(source_id+" => "+receipt["record_id"],flush=True)
    path=folder/"source_record_summary.json"
    summary={"schema":SCHEMA,"sources_reverified":len(source_ids),
             "durable_source_records":len(records),
             "total_source_bytes":sum(issues[x]["byte_length"] for x in source_ids),
             "subject_binding":"named_sha256_not_true_content_bound",
             "record_kind":KIND,"rights":"not_cleared",
             "tape_and_acquisition_untouched":True}
    if path.exists():
        if json.loads(path.read_text())!=summary:
            raise ValueError("existing summary differs")
    else:
        save_json(path,summary)
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private-root",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--cli",type=Path,required=True)
    a=p.parse_args()
    run(a.private_root.resolve(),("20261011T1644Z_audit3","20261011_i06_sega01"),
        "20261011_i09_independent_roi01","20261011_i08_temporal_admission",
        a.cli,a.run_id)


if __name__=="__main__":
    main()
