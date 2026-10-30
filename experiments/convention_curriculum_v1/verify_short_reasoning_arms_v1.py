#!/usr/bin/env python3
"""Independently verify paired Ultra direct/visible-rationale datasets.

Recompute token lengths from the pinned tokenizer, enforce input equality,
answer equality, exact source/candidate provenance and output boundaries.
This validation cannot resolve historical semantic eval contamination,
primary-source truth, or native CUDA serializer/EOS/loss masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

ARMS = ("direct", "reason_8", "reason_16", "reason_30")
EXPECTED_TOKENIZER_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load(path: Path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def check(directory: Path, tokenizer_path: Path):
    tok_bytes = tokenizer_path.read_bytes()
    if sha(tok_bytes) != EXPECTED_TOKENIZER_SHA:
        raise ValueError("tokenizer hash mismatch")
    t = Tokenizer.from_file(str(tokenizer_path))
    receipt = json.loads((directory / "PREPARE_RECEIPT.json").read_text(encoding="utf8"))
    if not receipt.get("paired_complete") or receipt.get("eligible_for_training"):
        raise ValueError("input fixture incomplete or incorrectly promoted")
    arm_rows = {arm: load(directory / (arm+".jsonl")) for arm in ARMS}
    counts = {arm: len(rows) for arm, rows in arm_rows.items()}
    if len(set(counts.values())) != 1 or not len(arm_rows["direct"]):
        raise ValueError("unbalanced number of examples")
    maps = {arm: {r["candidate_id"]: r for r in rows} for arm, rows in arm_rows.items()}
    if any(len(maps[arm]) != counts[arm] for arm in ARMS):
        raise ValueError("duplicate candidate in arm")
    direct_ids = set(maps["direct"])
    if any(set(maps[arm]) != direct_ids for arm in ARMS):
        raise ValueError("unequal example identities across arms")
    if any(sha((directory / (arm+".jsonl")).read_bytes()) != receipt["output_sha256"][arm]
           for arm in ARMS):
        raise ValueError("output file changed since prepare receipt")
    report = {"schema":"t64-visible-reasoning-paired-check-v1","passed":True,
              "training_ready":False,"tokenizer_sha256":sha(tok_bytes),
              "counts":counts,"examples":{},"source_family_disjointness_proven":False,
              "native_serialization_proven":False,"source_truth_independently_verified":False}
    for cid in sorted(direct_ids):
        baseline = maps["direct"][cid]
        answer = baseline["final_answer"]
        original_messages = baseline["messages"]
        if original_messages[-1]["content"] != answer:
            raise ValueError(f"direct output changed for {cid}")
        if len(t.encode(answer, add_special_tokens=False).ids) > 96:
            raise ValueError("answer exceeds 96")
        item = {"reasoning_tokens":{},"output_tokens":{}}
        for arm in ARMS:
            x = maps[arm][cid]
            for field in ("candidate_sha256","source_group","fact_cluster","topic","source_ids","source_shas",
                          "final_answer_sha256","final_answer","review_status","loss_roles"):
                if x[field] != baseline[field]:
                    raise ValueError(f"{cid} changes field {field} in {arm}")
            if x["role"] != "train" or x["native_teacher_cache_ready"] or x["teacher_scoring_candidate"]:
                raise ValueError("data incorrectly eligible for scoring")
            if sha(x["final_answer"].encode()) != x["final_answer_sha256"]:
                raise ValueError("answer digest mismatch")
            if x["messages"][:-1] != original_messages[:-1]:
                raise ValueError(f"changed user/earlier assistant context in {arm}")
            actual = x["messages"][-1]["content"]
            if arm == "direct":
                if actual != answer or x["rationale_tokens"] != 0 or x["rationale_prefix"]:
                    raise ValueError("direct arm mismatch")
            else:
                prefix = x["rationale_prefix"]
                if (not prefix.startswith("Reason: ") or not prefix.endswith("\n")
                    or not actual == prefix+"Answer: "+answer):
                    raise ValueError(f"{cid} malformed reasoning wrapper")
                n = len(t.encode(prefix,add_special_tokens=False).ids)
                if n != x["rationale_tokens"] or n > int(arm.split("_")[1]) or n <= 0:
                    raise ValueError("incorrect reasoning-token budget")
            nout = len(t.encode(actual,add_special_tokens=False).ids)
            if nout != x["output_tokens"] or nout > 96:
                raise ValueError("incorrect total output tokens or overflow")
            expected_extra = nout-len(t.encode(answer,add_special_tokens=False).ids)
            if x.get("extra_output_tokens") != expected_extra or expected_extra < 0:
                raise ValueError("incorrect full output-token overhead")
            item["reasoning_tokens"][arm] = x["rationale_tokens"]
            item["output_tokens"][arm] = nout
        report["examples"][cid] = item
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a = p.parse_args()
    r = check(a.dir,a.tokenizer)
    if a.report.exists():
        raise FileExistsError("verification receipt exists")
    a.report.write_text(json.dumps(r,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print(json.dumps({"passed":True,"paired_records":len(r["examples"]),
        "arms":len(ARMS),"ready_for_training":False,"report":str(a.report)}))


if __name__=="__main__":
    main()
