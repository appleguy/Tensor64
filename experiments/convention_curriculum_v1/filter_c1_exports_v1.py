#!/usr/bin/env python3
"""Nonmutating filter for canonical C1 curriculum score-admitted source rows.

Works on verified forge export; preserves original reviewer decisions and hashes.
Held and unsupported topic-format rows remain in the private authoring ledger.
"""
import argparse,hashlib,json,collections
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--forge-export",type=Path,required=True)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    reg=json.loads(a.registry.read_text())
    spec=json.loads(a.spec.read_text())
    assert reg["spec_id"]==spec["spec_id"]
    sources={s["source_id"]:s for s in reg["sources"]}
    families={f["family_id"]:f for f in reg["families"]}
    open_fams={fid for edge in reg["overlap_edges"] if edge["status"]=="open"
        for fid in edge["a"]+edge["b"]}
    accepted=[];held=[];reasons=collections.Counter()
    rows=[json.loads(x) for x in (a.forge_export/"examples.jsonl").read_text().splitlines()]
    for row in rows:
        faults=[]
        if spec["weights"]["joint_topic_format_bp"].get(row["topic"],{}).get(row["format"],0)==0:
            faults.append("noncanonical_topic_x_format")
        if row["role"]!="train" or not row["teacher_scoring_candidate"] or row["fixture_only"]:
            faults.append("forge_role_or_fixture")
        for sid in row["source_ids"]:
            if sid not in sources:
                faults.append("missing_c1_source");continue
            s=sources[sid];f=families[s["family_id"]]
            rights=spec["rights"]["classes"][s["rights_class"]]
            if s["role"]!="train" or f["role"]!="train":
                faults.append("source_family_role_not_train")
            if s["source_sha256"]!=row["source_shas"][sid] or s["source_group"]!=row["source_group"]:
                faults.append("source_identity_mismatch")
            if s.get("fixture_only") or not rights.get("creditable"):
                faults.append("rights_or_fixture_noncreditable")
            if s["family_id"] in open_fams or f["credit_state"]=="held_overlap":
                faults.append("c1_open_semantic_overlap")
        if faults:
            faults=sorted(set(faults))
            held.append({"candidate_id":row["id"],"topic":row["topic"],
                "format":row["format"],"source_group":row["source_group"],"reasons":faults})
            reasons.update(faults)
        else:
            accepted.append(row)
    if not accepted:raise ValueError("no canonical source-qualified records")
    a.out.mkdir(parents=True,mode=0o700)
    source=(a.forge_export/"examples.jsonl").read_bytes()
    qualified=("".join(json.dumps(r,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n" for r in accepted)).encode()
    (a.out/"examples.jsonl").write_bytes(qualified)
    receipt={
        "schema":"t64-c1-native-export-filter-v1",
        "canonical_spec_id":spec["spec_id"],
        "canonical_registry_sha256":sha(a.registry.read_bytes()),
        "canonical_spec_sha256":sha(a.spec.read_bytes()),
        "input_forge_export_sha256":sha(source),
        "output_sha256":sha(qualified),
        "input_review_accepted_rows":len(rows),
        "canonical_accepted_rows":len(accepted),
        "canonical_held_rows":len(held),
        "held_reason_counts":dict(reasons),
        "held_records":held,
        "original_review_verdicts_preserved":True,
        "filter_does_not_certify_global_eval_disjointness":True,
        "teacher_logits_generated":False,
    }
    (a.out/"C1_QUALIFICATION_v1.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:receipt[k] for k in ("input_review_accepted_rows","canonical_accepted_rows",
        "canonical_held_rows","held_reason_counts","output_sha256")}))
if __name__=="__main__":main()
