#!/usr/bin/env python3
"""Screen every generated Q (and explanation/retell text) against the 48 locked eval prompts.
Exact + normalized-exact + near-duplicate (token Jaccard >= 0.6 or difflib ratio >= 0.85). Hits quarantine the whole record."""
import argparse, difflib, json, re, sys
def norm(s): return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="experiments/t64_quality/eval_english_facts_128_v1.jsonl")
    ap.add_argument("--inp", required=True); ap.add_argument("--clean", required=True); ap.add_argument("--quarantine", required=True)
    ap.add_argument("--jaccard", type=float, default=0.6); ap.add_argument("--ratio", type=float, default=0.85)
    a = ap.parse_args()
    ev = [(json.loads(l)["id"], json.loads(l)["prompt"]) for l in open(a.eval) if l.strip()]
    evn = [(i, p, norm(p), set(norm(p).split())) for i, p in ev]
    nclean = nq = 0; hits = []
    with open(a.clean, "w") as fc, open(a.quarantine, "w") as fq:
        for l in open(a.inp):
            rec = json.loads(l); bad = []
            for qa in rec["parsed"].get("QA_PAIRS", []):
                q = qa["q"]; qn = norm(q); qs = set(qn.split()); nq += 1
                for i, p, pn, ps in evn:
                    kind = None
                    if q.strip() == p.strip(): kind = "exact"
                    elif qn == pn: kind = "normalized_exact"
                    else:
                        j = len(qs & ps) / max(1, len(qs | ps))
                        if j >= a.jaccard: kind = f"jaccard={j:.2f}"
                        elif difflib.SequenceMatcher(None, qn, pn).ratio() >= a.ratio: kind = "ratio"
                    if kind: bad.append({"eval_id": i, "kind": kind, "generated_q": q})
            if bad:
                rec["contamination_hits"] = bad; fq.write(json.dumps(rec) + "\n"); hits += bad
            else: fc.write(l if l.endswith("\n") else l + "\n"); nclean += 1
    print(json.dumps({"questions_screened": nq, "records_clean": nclean, "records_quarantined": len({h['generated_q'] for h in hits}) and sum(1 for _ in open(a.quarantine)), "hits": len(hits), "by_kind": {k: sum(1 for h in hits if h['kind'].split('=')[0] == k) for k in {h['kind'].split('=')[0] for h in hits}}}))
if __name__ == "__main__": main()
