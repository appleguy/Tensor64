#!/usr/bin/env python3
"""knowledge_v1 step 1b pass 2: English labels for every Wikidata item referenced by the fetched claims.
Serial polite wbgetentities (ids, props=labels, languages=en), resumable. Output labels.json {qid: label}.
Usage: kv1_labels.py WD_ENTITIES.jsonl OUTDIR
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from kv1_wikidata import call


def main():
    ents, out = Path(sys.argv[1]), Path(sys.argv[2])
    need, own = set(), {}
    for l in ents.open(encoding="utf8"):
        e = json.loads(l)
        if not e.get("qid"):
            continue
        if e.get("label"):
            own[e["qid"]] = e["label"]
        for vals in e["claims"].values():
            for v in vals:
                if "q" in v:
                    need.add(v["q"])
                if v.get("unit"):
                    need.add(v["unit"])
    lp = out / "labels.jsonl"
    have = dict(own)
    if lp.exists():
        for l in lp.open(encoding="utf8"):
            r = json.loads(l); have[r["q"]] = r["l"]
    todo = sorted(q for q in need if q not in have)
    print(f"labels: need {len(need)}, have {len(have)}, fetch {len(todo)}", flush=True)
    with lp.open("a", encoding="utf8") as fo:
        for i in range(0, len(todo), 50):
            b = todo[i:i + 50]
            j = call({"action": "wbgetentities", "ids": "|".join(b), "props": "labels", "languages": "en"})
            for q, e in j.get("entities", {}).items():
                lab = e.get("labels", {}).get("en", {}).get("value")
                fo.write(json.dumps({"q": q, "l": lab}, ensure_ascii=False) + "\n")
                have[q] = lab
            fo.flush()
            if (i // 50) % 20 == 0:
                print(i, len(todo), time.strftime("%H:%M:%S"), flush=True)
            time.sleep(0.4)
    final = {q: l for q, l in have.items() if l}
    (out / "labels.json").write_text(json.dumps(final, ensure_ascii=False), encoding="utf8")
    print("labels.json", len(final))

if __name__ == "__main__":
    main()
