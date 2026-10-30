#!/usr/bin/env python3
"""Narrow receipt-pinned screening vs selection/confirmation, NEVER lockbox.

Verifies each existing receipt's normalized file bytes; compares new
SCO-309 texts by exact normalized message and repeated content shingles.
No raw selected content is exported, printed, or fed to a model. This
cannot certify semantic or global decontamination.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter


def digest(x):
    return hashlib.sha256(x).hexdigest()


def words(x):
    return tuple(re.findall(r"[a-z0-9]+",unicodedata.normalize("NFKC",x).casefold()))


def shingles(w,n):
    return set(tuple(w[i:i+n]) for i in range(len(w)-n+1))


def exact_subspan(token_seq, normalized):
    needle=" ".join(token_seq)
    return needle==normalized or (len(token_seq)>=4 and needle in normalized)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role-root",type=Path,required=True)
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError("existing audit output")
    samples=[]
    for role in ("train","inner_dev"):
        for line in (a.panel/(role+".jsonl")).read_text(encoding="utf8").splitlines():
            if not line.strip():continue
            x=json.loads(line)
            for m in x["messages"]:
                w=words(m["content"])
                samples.append((x["id"],role,m["role"],w,shingles(w,4),shingles(w,6)))
    counts=Counter();collisions=[];paths={}
    for role in ("selection","confirmation"):
        f=a.role_root/(role+".receipt.json")
        r=json.loads(f.read_text())
        if r.get("role")!=role or not isinstance(r.get("items"),list):
            raise ValueError("wrong role receipt")
        paths[role]={"sha256":digest(f.read_bytes()),"count":len(r["items"])}
        for item in r["items"]:
            name=item["normalized_path"]
            full=a.role_root/role/name
            if not full.is_file() or full.is_symlink() or not full.resolve().is_relative_to((a.role_root/role).resolve()):
                raise ValueError("untrusted normalized role path")
            raw=full.read_bytes()
            if digest(raw)!=item["normalized_sha256"]:
                raise ValueError("role receipt bytes changed")
            # Treat binary/gibberish as absent rather than reconstruct a
            # fictitious unicode corpus. The verification still covers bytes.
            content=raw.decode("utf8","replace")
            w=words(content)
            sh4=shingles(w,4);sh6=shingles(w,6)
            normalized=" ".join(w)
            counts[role+":verified_files"]+=1
            for cid,source_role,message_role,token_seq,s4,s6 in samples:
                if not token_seq:continue
                needle=" ".join(token_seq)
                exact=exact_subspan(token_seq,normalized)
                common4=len(s4&sh4)
                common6=len(s6&sh6)
                if exact or common6>=2 or (common4>=3 and common4>=max(3,len(s4)*0.5)):
                    collisions.append({"record_id":cid,"new_role":source_role,
                                       "message_role":message_role,"legacy_role":role,
                                       "role_file_receipt_sha256":item["normalized_sha256"],
                                       "exact_content_subspan":bool(exact),
                                       "shared_4gram_count":common4,
                                       "shared_6gram_count":common6})
    receipt={"schema":"sco309-visible-selection-confirmation-narrow-overlap-v1",
             "label":"EXACT/NFKC/4-6GRAM SCOPE ONLY; NOT GLOBAL CLEAN",
             "roles_screened":paths,"new_messages_checked":len(samples),
             "collision_count":len(collisions),
             "collisions":collisions,
             "locked_role_opened":False,
             "train_historical_global_text_scan":False,
             "source_fact_family_semantics_proven":False,
             "approved_for_training":False,
             "remaining_legacy_residuals":"178 train/4 val legacy locked eval hits; 297 train/2 selection lexical exclusions; global family split not certified"}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as out:
        json.dump(receipt,out,indent=2)
        out.write("\n")
    print(json.dumps({"verified":dict(counts),"new_messages":len(samples),
                      "collisions":len(collisions),"lockbox_read":False}))


if __name__=="__main__":main()
