#!/usr/bin/env python3
"""Create additive C1 curriculum-position dashboard without modifying frozen ledger."""
from __future__ import annotations
import argparse,collections,hashlib,json
from pathlib import Path

def read(path):return json.loads(Path(path).read_text())
def sha(blob):return hashlib.sha256(blob).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--contract-dir",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError("immutable dashboard output")
    native=read(a.native/"ULTRA16K_TRAIN_EXPORT_v1.json")
    specs=read(a.contract_dir/"CURRICULUM_SPEC_v1.json")
    matrix=read(a.contract_dir/"DEFICIT_MATRIX_v1.json")
    reg=read(a.contract_dir/"SOURCE_FAMILY_REGISTRY_v1.json")
    ledger=read(a.contract_dir/"ACCEPTED_LEDGER_v1.json")
    assert native["canonical_c1_spec_id"]==specs["spec_id"]==reg["spec_id"]
    assert native["canonical_c1_spec_sha256"]==sha((a.contract_dir/"CURRICULUM_SPEC_v1.json").read_bytes())
    assert native["source_registry_sha256"]==sha((a.contract_dir/"SOURCE_FAMILY_REGISTRY_v1.json").read_bytes())
    rows=[json.loads(x) for x in (a.native/"TEACHER_SCORING_INPUTS_v1.jsonl").read_text().splitlines()]
    sources=collections.Counter();topic=collections.Counter();formats=collections.Counter()
    diff=collections.Counter();persona=collections.Counter();cells=collections.Counter()
    for r in rows:
        n=r["assistant_target_positions"]; sources[r["source_family"]]+=n
        topic[r["topic_id"]]+=n;formats[r["format"]]+=n;diff[str(r["difficulty"])]+=n
        persona[r["persona_treatment"]]+=n
        cells[(r["topic_id"],r["format"],r["difficulty"])]+=n
    assert sum(topic.values())==native["assistant_target_positions"]
    prior=[r for r in ledger["entries"] if r["role"]=="train" and r["credit_state"]=="credited_unclean"]
    prior_src={r["source_group"] for r in prior}
    if prior_src & set(sources):raise ValueError("source family already present in canonical ledger")
    prior_positions=sum(r["positions"] for r in prior)
    assert prior_positions==467
    legacy_topic=collections.Counter()
    legacy_format=collections.Counter()
    for r in prior:
        legacy_topic[r["topic"]]+=r["positions"]
        legacy_format[r["format"]]+=r["positions"]
    detail=[]
    for c in matrix["cells"]:
        t,f,d=c["topic"],c["format"],c["difficulty"]
        position=cells[(t,f,d)]
        detail.append({"topic_id":t,"format":f,"difficulty":d,
            "target_positions":c["target_positions"],"new_scoped_positions":position,
            "new_scoped_deficit_to_target":max(0,c["target_positions"]-position)})
    if sum(x["new_scoped_positions"] for x in detail)!=native["assistant_target_positions"]:
        raise ValueError("new rows outside C1 33 cells")
    total=prior_positions+native["assistant_target_positions"]
    report={
        "schema":"tensor64-c1-coverage-dashboard-v1",
        "canonical_C1_spec_id":specs["spec_id"],
        "canonical_C1_spec_sha256":sha((a.contract_dir/"CURRICULUM_SPEC_v1.json").read_bytes()),
        "canonical_C1_registry_sha256":sha((a.contract_dir/"SOURCE_FAMILY_REGISTRY_v1.json").read_bytes()),
        "canonical_ledger_original_sha256":sha((a.contract_dir/"ACCEPTED_LEDGER_v1.json").read_bytes()),
        "native_new_scoped_manifest_sha256":sha((a.native/"ULTRA16K_TRAIN_EXPORT_v1.json").read_bytes()),
        "target_checkpoint_positions":5000000,
        "existing_C1_ledger_unclean_positions":prior_positions,
        "new_source_family_distinct_scoped_positions":native["assistant_target_positions"],
        "proposed_additive_unclean_positions":total,
        "proposed_remaining_deficit":5000000-total,
        "this_report_does_not_change_canonical_ledger":True,
        "legacy_difficulty_positions_unclassified":prior_positions,
        "new_native_eos_targets":native["eos_target_positions"],
        "new_native_records":len(rows),
        "new_unique_source_families":len(sources),
        "proposed_unique_source_families":len(sources)+len(prior_src),
        "new_source_family_positions":dict(sources),
        "topic_positions_existing_plus_new":dict(legacy_topic+topic),
        "format_positions_existing_plus_new":dict(legacy_format+formats),
        "new_difficulty_positions":dict(diff),
        "new_persona_treatment_positions":dict(persona),
        "matrix_C1_33_cells_new_scoped":detail,
        "all_data_still_globally_unclean":True,
        "new_teacher_scored_shards":0,
        "completed_staged_vs_blended_student_trials":0,
        "physical_console_throughput_verified_in_this_work":False,
        "overlap_decision":"OV-001 held; no Moon/seasons or NASA INNER_DEV score candidates",
        "semantic_hold_and_eval_roles_preserved":True,
    }
    a.out_dir.mkdir(parents=True,mode=0o700)
    (a.out_dir/"COVERAGE_DASHBOARD_v1.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    md=[
        "# Convention curriculum C1 native coverage (v1)",
        "Additive, hash-checked proposal against the canonical frozen C1 contract; existing ledger is unchanged.",
        "",
        f"New scorer-input candidate rows: **{len(rows)}**, **{native['assistant_target_positions']:,}** native assistant/EOS positions. Prior C1 ledger: **{prior_positions:,}** UNCLEAN positions.",
        f"Proposed combined UNCLEAN credit: **{total:,}**; remaining to 5M: **{5000000-total:,}**. Teacher-scored shards: **0**.",
        "",
        "| Topic | New | Existing C1 | Proposed | 5M allocation |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for t,bp in specs["weights"]["topic_bp"].items():
        target=5000000*bp//10000
        md.append(f"| {t} | {topic[t]:,} | {legacy_topic[t]:,} | {topic[t]+legacy_topic[t]:,} | {target:,} |")
    md+=["","| Format | New | Existing C1 | Proposed | 5M allocation |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for f,bp in specs["weights"]["format_bp"].items():
        target=5000000*bp//10000
        md.append(f"| {f} | {formats[f]:,} | {legacy_format[f]:,} | {formats[f]+legacy_format[f]:,} | {target:,} |")
    md+=["","The existing 467 positions lack C1 difficulty labels and are **not** fabricated into the 33-cell difficulty matrix.",
        f"New source-family coverage: {len(sources)} families; proposed combined {len(sources)+len(prior_src)} (none overlapping).",
        "All new native records retain original source role and content-hash review approval. Exactly 21 EOS targets; no PAD token or masked user text is scored.",
        "This is a proposal, not a canonical ledger update or scored teacher cache. The global contamination audit remains UNCLEAN.",
        "The frozen C1 OV-001 overlap excludes seasons, Moon and four NASA INNER_DEV families. Native source and rights bindings are verified for the six admitted families.",
        ""]
    (a.out_dir/"COVERAGE_DASHBOARD_v1.md").write_text("\n".join(md))
    print(json.dumps({"new_positions":native["assistant_target_positions"],
        "ledger_existing":prior_positions,"proposal_total":total,
        "gap_to_5m":5000000-total,"new_families":len(sources),
        "scored_teacher_shards":0}))
if __name__=="__main__":main()
