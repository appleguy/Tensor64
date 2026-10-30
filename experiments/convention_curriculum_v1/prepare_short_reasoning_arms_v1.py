#!/usr/bin/env python3
"""Prepare exact-tokenizer, source-bound Ultra direct/short-rationale matched arms.

This is a TRAIN-role *experimental fixture*, not an approved student corpus.
Never imports model weights, starts a trainer, accesses evaluation lockboxes or
modifies the curated source registry. Source reviewers and native serializers
retain final promotion authority. Rationale text is assistant-drafted and remains
visible in scratchpad arms; no hidden teacher chain of thought is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

TOKENIZER_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
ROLES = ("direct", "reason_8", "reason_16", "reason_30")
MAX_ANSWER_TOKENS = 96

# Draft rationales are *original annotations*, not teacher reasoning traces.
# They are reviewed against each actual source summary before acceptance.
RATIONALES = {
    "p-cb7e43eaf9067baf-002": (
        "Pak needed.",
        "Original controllers use the separate optional Rumble Pak.",
        "The modern controller includes rumble, but the original requires an optional Rumble Pak instead. The hardware differs."
    ),
    "p-2a92f558dcb22762-001": (
        "We see changing sunlight.",
        "The Moon reflects sunlight; its orbit changes our view.",
        "Half the Moon is lit by the Sun. As it orbits Earth, different portions become visible to us. That changing view creates phases."
    ),
    "p-7e9f3fcb7d5aa72a-001": (
        "Ports: four.",
        "Count the four controller ports on the N64.",
        "Nintendo identifies four controller ports on the Nintendo 64. The question asks for built-in ports, not the number of controllers currently connected."
    ),
    "p-ed02da4454b179eb-001": (
        "A console.",
        "Ultra is a fictional personality for the N64 console.",
        "The character is the Nintendo 64 console herself, personified. She is friendly and clever but is not a separate human living inside a cartridge."
    ),
    "p-ed02da4454b179eb-002": (
        "Not human.",
        "Ultra is a personified Nintendo 64, not a person.",
        "Ultra is the Nintendo 64 console, depicted with a friendly feminine persona. Her character does not imply a human body or biological identity."
    ),
    "p-8cbaf0df93282e7b-001": (
        "Use the corrected color.",
        "The visitor changed the planet from red to green.",
        "The original plan has a blue paper moon, red paper planet, and one cardboard rocket. A later visitor correction replaces red with green."
    ),
    "p-e2f548a6d3af22f8-001": (
        "Moon gravity.",
        "Tides arise from the gravitational pull of Moon and Sun.",
        "Tides are gradual sea-level changes driven by gravitational effects of the Moon and the Sun. No local timetable or tide height follows from that fact."
    ),
    "p-e2f548a6d3af22f8-002": (
        "High minus low.",
        "Tidal range means the vertical gap between high and low tide.",
        "At a coast, high tide gives a higher water level and low tide a lower one. The vertical difference between those levels is tidal range."
    ),
}


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_jsonl(path: pathlib.Path) -> list:
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def validate_sources(rows):
    ids = {}
    for row in rows:
        sid = row["source_id"]
        if sid in ids:
            raise ValueError(f"duplicate source {sid}")
        if digest(row["text"].encode()) != row["source_sha256"]:
            raise ValueError(f"source digest mismatch: {sid}")
        ids[sid] = row
    return ids


def validate_candidates(rows, sources, reference_ids):
    names = set()
    result = []
    for row in rows:
        c = row.get("candidate", row)
        cid = c["candidate_id"]
        if cid in names:
            raise ValueError("duplicate candidate " + cid)
        names.add(cid)
        if cid not in reference_ids:
            raise ValueError("unregistered rationale: " + cid)
        if row.get("review_status") != "UNCLEAN_AWAIT_INDEPENDENT_REVIEW":
            raise ValueError("unexpected review status; inspect provenance")
        # Verify the canonical authoring-kit seal, not merely a self-reported hash.
        import forge
        forge.check_seal(c, "candidate_sha256")
        if c["role"] != "train" or c["fixture_only"] or not c["source_approved_for_training"]:
            raise ValueError("non-training or fixture source")
        if not c.get("source_ids"):
            raise ValueError("missing source identities")
        for sid in c["source_ids"]:
            if sid not in sources or c["source_shas"][sid] != sources[sid]["source_sha256"]:
                raise ValueError(f"unqualified source {sid}")
            if sources[sid]["role"] != "train" or not sources[sid]["approved_for_training"]:
                raise ValueError(f"source not train approved {sid}")
        if not c.get("messages") or c["messages"][-1]["role"] != "assistant":
            raise ValueError("last message must be final answer")
        if c["record_type"] not in ("qa", "dialogue"):
            raise ValueError("only accepted dialogue and QA in this pilot")
        if len([x for x in c["messages"] if x["role"] == "assistant"]) not in (1, 2):
            raise ValueError("bad assistant-turn count")
        if c["record_type"] == "dialogue" and [x["role"] for x in c["messages"]] != ["user","assistant","user","assistant"]:
            raise ValueError("dialogue turn order")
        for e in c["evidence"]:
            if e["quote"] not in sources[e["source_id"]]["text"]:
                raise ValueError("evidence changed")
        result.append(c)
    if names != set(reference_ids):
        raise ValueError("candidate count/identity incomplete")
    return sorted(result, key=lambda c: c["candidate_id"])


def encode_exact(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def select_reasoning(tokenizer, samples, budget: int):
    """Choose the largest *complete* authored explanation within token cap."""
    possible = []
    for s in samples:
        rendered = "Reason: " + s.strip() + "\n"
        n = len(encode_exact(tokenizer, rendered))
        if n <= budget:
            possible.append((n, rendered))
    return max(possible) if possible else None


def build(reviewed, source_rows, tokenizer, tokenizer_sha):
    if tokenizer_sha != TOKENIZER_SHA:
        raise ValueError("not the selected Lightning Global-mass 16K tokenizer")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    sources = validate_sources(source_rows)
    candidates = validate_candidates(reviewed, sources, RATIONALES)
    outputs = {arm: [] for arm in ROLES}
    report = {"schema": "t64-ultra-reasoning-arms-prepare-v1",
              "tokenizer_sha256": tokenizer_sha, "roles": list(ROLES),
              "source_role": "train", "selection_or_confirmation_used": False,
              "prepared_for_training": False, "native_serializer_validated": False,
              "original_review_level": "existing Training source-summary review; not independently fact verified",
              "rows": {}, "errors": []}
    for c in candidates:
        cid = c["candidate_id"]
        answer = c["messages"][-1]["content"]
        if not answer.strip():
            raise ValueError("empty answer")
        output_hash = digest(answer.encode())
        orig_msgs = c["messages"]
        raw_answer_tokens = len(encode_exact(tok, answer))
        if raw_answer_tokens > MAX_ANSWER_TOKENS:
            raise ValueError(f"direct answer exceeds {MAX_ANSWER_TOKENS}: {cid}")
        record = {"candidate_id": cid, "candidate_sha256": c["candidate_sha256"],
                  "role": "train", "source_group": c["source_group"], "fact_cluster": c["fact_cluster"],
                  "topic": c["topic"], "source_ids": c["source_ids"],
                  "source_shas": c["source_shas"], "final_answer_sha256": output_hash,
                  "review_status": "UNCLEAN_EXPERIMENTAL_AWAIT_INDEPENDENT_REVIEW",
                  "source_type": "source_summary_reviewed_existing_row",
                  "not_teacher_reasoning_trace": True}
        report["rows"][cid] = {"answer_tokens":raw_answer_tokens,
                               "variants": {}, "source_group":c["source_group"]}
        for arm in ROLES:
            messages = [dict(m) for m in orig_msgs]
            rationale_tokens = 0
            if arm == "direct":
                final = answer
            else:
                budget = int(arm.split("_")[1])
                selected = select_reasoning(tok, RATIONALES[cid], budget)
                if selected is None:
                    report["errors"].append(f"{cid} missing complete rationale <= {budget}")
                    continue
                rationale_tokens, reason = selected
                final = reason + "Answer: " + answer
            all_answer_tokens = len(encode_exact(tok, final))
            if all_answer_tokens > MAX_ANSWER_TOKENS:
                report["errors"].append(f"{cid} {arm} total output exceeds 96")
                continue
            messages[-1]["content"] = final
            # All supervised data remain literal assistant turns; native
            # tokenization, EOS, loss spans and source disjointness still needed.
            actual_extra_tokens = all_answer_tokens - raw_answer_tokens
            result = dict(record, mode=arm, messages=messages,
                          final_answer=answer,
                          output_tokens=all_answer_tokens,
                          direct_answer_tokens=raw_answer_tokens,
                          rationale_tokens=rationale_tokens,
                          rationale_prefix=final[:-len("Answer: " + answer)] if arm != "direct" else "",
                          # Full text overhead includes "Answer: ", not just the rationale.
                          extra_output_tokens=actual_extra_tokens,
                          estimated_n64_extra_seconds_min=round(actual_extra_tokens/2,2),
                          estimated_n64_extra_seconds_max=round(actual_extra_tokens/1,2),
                          loss_roles=["assistant"], native_teacher_cache_ready=False,
                          teacher_scoring_candidate=False)
            outputs[arm].append(result)
            report["rows"][cid]["variants"][arm] = {"tokens":all_answer_tokens,
                 "reasoning_tokens":rationale_tokens, "final_sha256":output_hash}
    report["per_arm_counts"] = {key:len(value) for key,value in outputs.items()}
    report["paired_complete"] = (not report["errors"] and
         all(len(v)==len(candidates) for v in outputs.values()))
    report["eligible_for_training"] = False
    return outputs, report


def atomic_text(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing overwrite: {path}")
    tmp=path.with_name(path.name+".writing")
    try:
        with tmp.open("x", encoding="utf8") as f:
            f.write(content)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(outputs, report, out):
    if out.exists():
        raise FileExistsError("output destination must be new")
    out.mkdir(parents=True)
    hashes={}
    for arm,rows in outputs.items():
        content="".join(json.dumps(x,sort_keys=True,ensure_ascii=False)+"\n" for x in rows)
        p=out/(arm+".jsonl")
        atomic_text(p,content)
        hashes[arm]=digest(content.encode())
    report["output_sha256"]=hashes
    atomic_text(out/"PREPARE_RECEIPT.json",json.dumps(report,ensure_ascii=False,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed",type=pathlib.Path,required=True)
    parser.add_argument("--sources",type=pathlib.Path,required=True)
    parser.add_argument("--tokenizer",type=pathlib.Path,required=True)
    parser.add_argument("--out",type=pathlib.Path,required=True)
    args=parser.parse_args()
    sha=digest(args.tokenizer.read_bytes())
    outputs,report=build(load_jsonl(args.reviewed),load_jsonl(args.sources),args.tokenizer,sha)
    report["input_files_sha256"] = {
        "existing_reviewed_candidates": digest(args.reviewed.read_bytes()),
        "source_registry": digest(args.sources.read_bytes()),
    }
    report["rationales_type"] = "assistant-drafted source-summary annotations, not teacher hidden traces"
    write(outputs,report,args.out)
    print(json.dumps({"output":str(args.out),"paired_complete":report["paired_complete"],
        "counts":report["per_arm_counts"],"errors":report["errors"],
        "tokenizer_sha256":sha,"promoted":False},indent=2))


if __name__=="__main__":
    main()
