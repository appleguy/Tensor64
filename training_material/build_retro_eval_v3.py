#!/usr/bin/env python3
"""Derive exactly 90 NEW distinct factual probes from original pre-2002 RFCs.

Not a claim of 90 independent document sources or independent human reviews:
these are 90 separate code/value mappings, checked against original documents.
Uses raw RFC snapshots ONLY for parsing, not training. Must pin exact SHA-256.
Creates v3 = the immutable 210-case v2 + 90 new factual assertions.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE / "retro_eval_210_v2.jsonl"
NEW = HERE / "retro_eval_300_v3.jsonl"
LOCK = HERE / "retro_eval_300_v3.lock.json"

# Snapshot digests are required, computed once from exact RFC Editor bytes.
SHA_RECORD = HERE / "source_manifests/rfc_eval_snapshot_hashes.json"
SOURCE_URLS = {
    1035: "https://www.rfc-editor.org/rfc/rfc1035.txt",
    1459: "https://www.rfc-editor.org/rfc/rfc1459.txt",
    2616: "https://www.rfc-editor.org/rfc/rfc2616.txt",
}

def source(rfc_root: Path, num: int) -> list[str]:
    path = rfc_root / f"rfc{num}.txt"
    payload = path.read_bytes()
    pinned = json.loads(SHA_RECORD.read_text())[str(num)]
    if hashlib.sha256(payload).hexdigest() != pinned:
        raise ValueError(f"RFC {num}: source digest mismatch")
    return payload.decode("utf-8").splitlines()

def derive(rfc_root: Path) -> list[dict]:
    out = []
    def add(num: int, line: int, factid: str, question: str, answer: str, family: str):
        if not question or not answer:
            raise ValueError("empty fact")
        out.append({
            "id": f"t64_v3_fact_{len(out)+1:03d}",
            "schema_version": "t64-eval-v3", "kind": "factual_anchor",
            "split": "test", "source_family": family,
            "domain": "historical_internet_standards",
            "question": question, "gold_answer": answer,
            "source_url": SOURCE_URLS[num],
            "evidence_locator": f"RFC {num}, original plain-text line {line}",
            "source_sha256": json.loads(SHA_RECORD.read_text())[str(num)],
            "independent_fact_id": factid,
            "review_status": "primary_document_line_matched; requires_human_gold_adjudication",
            "frozen": True
        })
    # 24 facts: RFC 1035 TYPEs (16), QTYPE-only (4), and CLASS (4).
    r1035 = source(rfc_root,1035)
    choices = {"TYPE": [], "QTYPE": [], "CLASS": []}
    section = None
    for line_no, line in enumerate(r1035,1):
        header = re.match(r"^3\.2\.(\d)\. (TYPE|QTYPE|CLASS|QCLASS) values",line)
        if header:
            section=header.group(2)
            continue
        if line.startswith("3.3.") or line.startswith("3.2.5."):
            section=None
        if section not in choices:
            continue
        match = re.match(r"^([A-Z*]{1,8})\s+(\d{1,3})\s+(.+?)\s*$", line)
        if match:
            name,code,meaning=match.groups()
            choices[section].append((line_no,name,code,meaning))
    assert [len(choices[k]) for k in ("TYPE","QTYPE","CLASS")]==[16,4,4], [(k,len(v)) for k,v in choices.items()]
    for section in ("TYPE","QTYPE","CLASS"):
        for line_no,name,code,meaning in choices[section]:
            add(1035,line_no,f"rfc1035_{section}_{name}",
                f"According to RFC 1035, what DNS {section} number represents {name}?",
                code,"rfc1035_1987")
    # 41 different numeric response code/reason mappings from RFC 2616.
    r2616=source(rfc_root,2616)
    statuses=[]
    for line_no,line in enumerate(r2616,1):
        m=re.match(r"^10\.\d+\.\d+\s+(\d{3})\s+(.+?)\s*$",line)
        if m: statuses.append((line_no,*m.groups()))
    assert len(statuses)==41, len(statuses)
    assert len({x[1] for x in statuses})==41
    for line_no,code,reason in statuses:
        add(2616,line_no,f"rfc2616_http_{code}",
            f"In the original 1999 HTTP/1.1 RFC 2616, what reason phrase is assigned to status {code}?",
            reason, "rfc2616_1999")
    # 25 distinct RFC 1459 numeric message-name mappings: early error list,
    # explicitly verify every entry is in the primary document.
    r1459=source(rfc_root,1459)
    codes={}
    in_numeric_section=False
    for line_no,line in enumerate(r1459,1):
        if line.startswith("6.1 Error Replies."):
            in_numeric_section=True
        if line.startswith("7. Client and server authentication"):
            in_numeric_section=False
        if not in_numeric_section:
            continue
        m=re.match(r"^\s{8}(\d{3})\s+((?:ERR|RPL)_[A-Z0-9_]+)\s*$",line)
        if m:
            number,name=m.groups()
            codes.setdefault(number,(line_no,name))
    assert len(codes)>=25, len(codes)
    for code,(line_no,name) in sorted(codes.items(),key=lambda x:int(x[0]))[:25]:
        add(1459,line_no,f"rfc1459_numeric_{code}",
            f"In the original IRC RFC 1459, which named numeric reply/error corresponds to {code}?",
            name,"rfc1459_1993")
    assert len(out)==90, len(out)
    assert len({r["independent_fact_id"] for r in out})==90
    return out

def render(root: Path)->bytes:
    previous=[json.loads(x) for x in V2.read_text().splitlines() if x.strip()]
    if len(previous)!=210:
        raise ValueError("v2 benchmark changed")
    facts=derive(root)
    content=[]
    for old in previous:
        old["schema_version"]="t64-eval-v3"
        content.append(old)
    content.extend(facts)
    return ("".join(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n" for row in content)).encode()

def run(root:Path,write:bool)->dict:
    payload=render(root)
    meta={"schema_version":"t64-eval-v3","rows":300,
          "source_base":"retro_eval_210_v2.jsonl",
          "independent_factual_anchors":150,
          "derived_factual_paraphrases":90,"multiturn":30,"abstention":30,
          "human_gold_certified":False,
          "sha256":hashlib.sha256(payload).hexdigest(),
          "review_note":"RFC-based facts are machine-grounded via code/line extraction, NOT second-reviewed or proof of full corpus legal reuse."}
    if write:
        with NEW.open("xb") as f: f.write(payload)
        with LOCK.open("x") as f: f.write(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    if NEW.read_bytes()!=payload or json.loads(LOCK.read_text())!=meta:
        raise ValueError("v3 evaluation drift or missing lock")
    return meta

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-dir",type=Path,required=True)
    ap.add_argument("--create",action="store_true")
    args=ap.parse_args()
    try: print(json.dumps(run(args.source_dir,args.create),indent=2))
    except (OSError,ValueError,KeyError,AssertionError,TypeError) as e:
        print(f"eval v3 error: {e}",file=__import__("sys").stderr);raise SystemExit(2)
