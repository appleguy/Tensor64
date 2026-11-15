#!/usr/bin/env python3
"""drop_check.py (M5): precision of admit.go's key/anchor decontam drops. 200 seeded dropped docs per acquisition source are pulled from the raw jsonl;
a drop counts as a true hit if the doc shares a word 8-gram or 13-gram with the eval item named in the reason. usage: drop_check.py WORK"""
import sys, os, re, json, glob, collections
import numpy as np
H = os.path.expanduser("~/b913l8"); W = sys.argv[1]
def words(t): return re.findall(r"[a-z0-9]+", t.lower())
def grams(ws, n): return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}
ev = {}
for f in [f"{H}/evals/{n}.jsonl" for n in ("fixed95_references", "loop_eval_questions95", "blind_screen_128_prompts", "panel391", "heldout200")]:
    for j, line in enumerate(open(f)):
        if not line.strip(): continue
        m = json.loads(line)
        q = m.get("question") or m.get("prompt") or ""
        for k in ("answer", "neutral_reference", "ultra_reference", "source_passage"):
            pass
        txt = " ".join([q] + [m[k] for k in ("answer", "neutral_reference", "ultra_reference", "source_passage") if m.get(k)])
        ev[f"{os.path.basename(f)}#{j}"] = (txt, words(txt))
rng = np.random.default_rng(1996); res = {}
for src in ("cosmopedia_v2", "fineweb_edu_dedup", "dclm_edu"):
    drops = [json.loads(l) for l in open(f"{H}/adm/{src}/dropped_decontam.jsonl")]
    by = collections.Counter(d["reason"].split(":")[0] for d in drops)
    pick = {drops[i]["id"]: drops[i] for i in rng.choice(len(drops), 200, replace=False)}
    found = {}
    with open(f"{H}/jsonl/{src}.jsonl", "rb") as fh:
        for line in fh:
            if not pick: break
            i = line[8:line.index(b'"', 8)].decode()
            if i in pick:
                found[i] = json.loads(line)["text"]; pick.pop(i)
    n8 = n13 = 0; ex = []
    for i, t in found.items():
        d = next(x for x in drops if x["id"] == i) if False else None
    dd = {x["id"]: x for x in drops}
    for i, t in found.items():
        r = dd[i]["reason"]; key = r.split(":", 1)[1]
        txt, ew = ev[key]; dw = words(t)
        g8 = bool(grams(dw, 8) & grams(ew, 8)); g13 = bool(grams(dw, 13) & grams(ew, 13))
        n8 += g8; n13 += g13
        if not g8 and len(ex) < 3: ex.append({"id": i, "reason": r, "eval": txt[:160], "doc": t[:260]})
    res[src] = {"dropped_total": len(drops), "by_reason": dict(by), "checked": len(found), "with_8gram": n8, "with_13gram": n13, "examples_no_overlap": ex}
    print(src, res[src]["dropped_total"], dict(by), len(found), n8, n13, flush=True)
json.dump(res, open(f"{W}/drop_check.json", "w"), indent=1)
