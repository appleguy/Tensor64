"""Build source-pinned *research-only* English ASCII tokenizer panels.

Run only on Mac Pro where the PRIVATE normalized originals reside. The resulting
source text remains in a mode-0700 private staging directory, transferred
host-to-host to WRX80 without exposing raw text or row identifiers in output.

CRITICAL: No output is cleared for student training, teacher training, or
production release. The upstream rights_status explicitly says unreviewed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013")
BASE = ROOT/"normalized_250k_v3"
REFERENCE = ROOT/"normalized_reference_math_sft_v3"
PREVIOUS = Path("/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022")
SOURCES = {
    "fineweb": (BASE/"fineweb_dedup0.jsonl", "edbea5fefaf0aa320056a099a8f96a23e7c2d675b78fefd3e3a7ef7eb8152822", 7000),
    "dclm": (BASE/"dclm_edu0.jsonl", "8b5bdcafac367a086c52de27b3ac542376b38c94bee5ec9b75015a0b5071ae46", 7000),
    "cosmopedia": (BASE/"cosmopedia0.jsonl", "9bb79297cd586503d9d18099fd75358db1459ef0425180b9551a7c10fbd42891", 7000),
    "finemath": (REFERENCE/"finemath0.jsonl", "ef9d02eb4acc30a303e96a965bab5249e338e6d1c81d0c22627b31b60e794e36", 3500),
    "wikipedia": (REFERENCE/"wikipedia_en0.jsonl", "f4d1e5193a8a5216b8f9e2469a1ffb150abae3957fadf29f0eb2a1106e37be8b", 2500),
}
# HMAC-like fixed public-seed source-group partition, not a claim of global
# semantic independence. All rows from the same source_group go to one role.
SPLIT_TAG = b"t64-ascii16k-large-v2-design-domain-test-20261101"
LEGACY_SHA = "6f9d451dc0878df256b11d0df28664bed18b50800f8f7cedb9c03db6a09ba409"
DIAG_SHA = "d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00"
MAX_EXCERPT = 1024
MIN_EXCERPT = 512
MAX_SCAN = 170000


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def key(value: str):
    return hashlib.sha256(SPLIT_TAG + b"\x00" + value.encode("utf8")).hexdigest()


def doc_text(value: Any):
    if not isinstance(value,str):
        return None
    candidate=value[:MAX_EXCERPT]
    if len(candidate)<MIN_EXCERPT or not candidate.isascii():
        return None
    return candidate


def parent_lineage():
    common=PREVIOUS/"common_train.jsonl"
    derived=PREVIOUS/"ascii_only_diagnostics_20261101/ascii_only_train_role_713.jsonl"
    if sha(common)!=LEGACY_SHA or sha(derived)!=DIAG_SHA:
        raise RuntimeError("legacy source hash drift")
    # Original source identities are private. Save *only* a private salted
    # source_index / fineweb_row digest for each prior excerpt.
    src={}
    for line in common.open(encoding="utf8"):
        row=json.loads(line)
        raw=row["text"].encode("utf8")
        digest=hashlib.sha256(raw).hexdigest()
        if digest in src:raise RuntimeError("ambiguous duplicate common text")
        src[digest]=(row["source_index"], row["fineweb_row"])
    matches=0
    source_indices=set()
    fineweb_indices=set()
    group_hashes=[]
    for line in derived.open(encoding="utf8"):
        row=json.loads(line)
        item=src.get(hashlib.sha256(row["text"].encode("ascii")).hexdigest())
        if item is None:raise RuntimeError("713-to-parent source lineage fails")
        matches+=1
        source_indices.add(item[0])
        fineweb_indices.add(item[1])
        group_hashes.append(key("fineweb_doc:"+str(item[1])))
    if matches!=713 or len(source_indices)!=713 or len(fineweb_indices)!=713:
        raise RuntimeError("legacy identity join is not 1:1")
    return {"common_sha256":LEGACY_SHA,"derived_sha256":DIAG_SHA,
            "joined_derived_rows":matches,"unique_source_indices":len(source_indices),
            "unique_fineweb_rows":len(fineweb_indices),
            "lineage_type":"source_index + fineweb_row in private parent; not publisher-domain metadata",
            "publisher_domain_certified":False}


def simhash(text: str):
    words = text.lower().split()
    counts=[0]*64
    # sample 5-gram shingles with 50% stride for bounded CPU
    for i in range(0,max(0,len(words)-4),2):
        x=" ".join(words[i:i+5]).encode("utf8")
        h=int.from_bytes(hashlib.blake2b(x,digest_size=8).digest(),"big")
        for bit in range(64):
            counts[bit] += (1 if (h>>bit)&1 else -1)
    return sum((1<<i) for i,v in enumerate(counts) if v>=0)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    out=args.out
    if out.exists():
        raise FileExistsError("create-only private staging directory already exists")
    old=os.umask(0o077)
    try:
        out.mkdir(parents=True,mode=0o700)
    finally:
        os.umask(old)
    orig=parent_lineage()
    collected={"design":[],"webdomain_diagnostic":[],"wikipedia_diagnostic":[]}
    global_texts=set()
    all_group_roles={}
    inspected=Counter()
    dropped=Counter()
    source_sha_actual={}
    role_group_counts=defaultdict(set)
    sampled_ascii_bytes=Counter()
    for name,(src,expected,quota) in SOURCES.items():
        found=0
        src_hash=hashlib.sha256()
        with src.open("rb") as f:
            for line in f:
                src_hash.update(line)
                inspected[name]+=1
                if inspected[name]>MAX_SCAN:
                    # Still hash all the remaining bytes to verify exact pinned
                    # source, without materializing additional rows.
                    for part in iter(lambda:f.read(8<<20),b""):
                        src_hash.update(part)
                    break
                if found>=quota:
                    for part in iter(lambda:f.read(8<<20),b""):
                        src_hash.update(part)
                    break
                row=json.loads(line)
                if row.get("rights_status")!="private_research_only_release_unreviewed":
                    raise RuntimeError("unexpected rights policy; review before using")
                group=row.get("source_group")
                if not isinstance(group,str) or not group:
                    dropped[name+":no_group"]+=1
                    continue
                if not isinstance(row.get("source_revision"),str):
                    raise RuntimeError("missing source revision")
                text=doc_text(row.get("text"))
                if text is None:
                    dropped[name+":not_ascii_1024"]+=1
                    continue
                # Research-only source-family membership: the dataset identity
                # is the outer family; source_group keeps domains or records
                # together within and across datasets.
                if name=="wikipedia":
                    role="wikipedia_diagnostic"
                elif group.startswith("webdomain:") and (int(key(group)[:8],16)%8)==0:
                    role="webdomain_diagnostic"
                else:
                    role="design"
                if name in ("cosmopedia","finemath") and role!="design":
                    # no concept-level guarantee even with unique source_group;
                    # these sources contribute only to the tokenizer design.
                    dropped[name+":non_design"]+=1
                    continue
                # Ensure non-Wikipedia research diagnostic has only source groups
                # which are not part of design. No candidate is ever trained on
                # the Wiki family.
                domain_role="webdomain_diagnostic" if role=="webdomain_diagnostic" else "design"
                if group in all_group_roles and all_group_roles[group] != domain_role:
                    raise RuntimeError("source group role drift")
                if name!="wikipedia":all_group_roles[group]=domain_role
                digest=hashlib.sha256(text.encode("ascii")).hexdigest()
                if digest in global_texts:
                    dropped[name+":exact_duplicate"]+=1
                    continue
                global_texts.add(digest)
                found+=1
                role_group_counts[role].add(group)
                sampled_ascii_bytes[role]+=len(text)
                collected[role].append({
                    "text":text, "source_dataset":name,
                    "source_group_hash":key(group),
                    "source_doc_hash":key(name+":"+str(row.get("source_id") or row.get("id") or digest)+":"+digest),
                    "source_role":"research_only_tokenizer",
                    "diagnostic_split":role})
        actual=src_hash.hexdigest()
        if actual!=expected:
            raise RuntimeError(f"source hash mismatch: {name}")
        source_sha_actual[name]=actual
        if found<quota:
            raise RuntimeError(f"insufficient ASCII eligible source: {name}: {found} < {quota}")
    # Near-text cross-role screen. Do not relabel any source or train eval.
    # Cross-role 4x16-bit locality bands flag possible approximate overlaps.
    buckets=defaultdict(set)
    simh={}
    for role in ("design","webdomain_diagnostic","wikipedia_diagnostic"):
        for row in collected[role]:
            h=simhash(row["text"])
            simh[row["source_doc_hash"]]=h
            for band in range(4):
                buckets[(band,(h>>(band*16))&0xffff)].add((role,row["source_doc_hash"]))
    # Count candidates and reject potential cross-role near duplicates instead
    # of pretending a semantic contamination certificate.
    suspicious=set()
    candidates=0
    for entries in buckets.values():
        if len(entries)<2 or len(entries)>160:
            # Ignore extremely common buckets, prevent quadratic blowup.
            continue
        entry=sorted(entries)
        for i,(r,a) in enumerate(entry):
            for s,b in entry[i+1:]:
                if r==s:continue
                candidates+=1
                if (simh[a]^simh[b]).bit_count()<=3:
                    suspicious.add((r,a))
                    suspicious.add((s,b))
    if suspicious:
        for role in list(collected):
            if role=="design":
                # Do not drop from design after fitting. Quarantine diagnostic
                # rows only; if design near-duplicates a diagnostic, remove the
                # diagnostic, not train/design source.
                continue
            kept=[]
            for row in collected[role]:
                if (role,row["source_doc_hash"]) in suspicious:
                    dropped[role+":near_duplicate_quarantined"]+=1
                else:kept.append(row)
            collected[role]=kept
    # Exact cross-role and source-group disjointness independently validate.
    overlap_keys={role:{r["source_group_hash"] for r in rows}
                  for role,rows in collected.items()}
    for i,a in enumerate(overlap_keys):
        for b in list(overlap_keys)[i+1:]:
            if overlap_keys[a]&overlap_keys[b]:
                raise RuntimeError(f"source-group overlap {a}/{b}")
    sample_hashes={}
    records={}
    for role,rows in collected.items():
        if not rows:raise RuntimeError("empty panel role")
        path=out/(role+".jsonl")
        with path.open("x",encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps(row,sort_keys=True,ensure_ascii=True)+"\n")
        sample_hashes[role]=sha(path)
        records[role]={"documents":len(rows),
                       "ascii_bytes":sum(len(r["text"]) for r in rows),
                       "source_groups":len({r["source_group_hash"] for r in rows}),
                       "by_dataset":dict(Counter(r["source_dataset"] for r in rows)),
                       "sha256":sample_hashes[role]}
    result={"schema":"tensor64-ascii16k-large-source-group-blocked-research-v2",
            "data_policy":"private research only; NOT student-training-approved",
            "source_rights_flag":"private_research_only_release_unreviewed",
            "legacy_parent_join":orig,
            "source_hashes":source_sha_actual,
            "read_only_originals":True,"source_family_disjoint_by_publisher":True,
            "group_disjoint_for_webdomain":True,
            "semantic_disjoint_certified":False,
            "text_exact_duplicates_included":0,
            "source_train_role_authorized":False,
            "retention":"keep private staging through 2026-11-30 for comparison, then owner-review cleanup",
            "excerpt_length":MAX_EXCERPT,
            "source_rows_scanned":dict(inspected),
            "excluded":dict(dropped),
            "potential_simhash_pairs_screened":candidates,
            "potential_near_duplicate_rows_flagged":len(suspicious),
            "panels":records}
    receipt=out/"PANEL_MANIFEST_V2.json"
    with receipt.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    print("RESEARCH_ONLY_PANELS",json.dumps({"manifest_SHA256":sha(receipt),
        "legacy_join":orig,"panels":records,"excluded":dict(dropped),
        "near_duplicate_quarantine":len(suspicious)},sort_keys=True))
if __name__=="__main__":main()
