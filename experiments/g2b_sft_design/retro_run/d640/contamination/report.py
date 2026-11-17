"""report.py OUT CONTAMINATION.md: join items.json (prep_evals.py) with hits.tsv (scan.go) into the per-set overlap report."""
import collections, json, sys
out, md = sys.argv[1], sys.argv[2]
BINS = ("retro(fineweb)", "general(tinystories)", "p2(instruct)")
items = json.load(open(f"{out}/items.json"))
hit = {}
for line in open(f"{out}/hits.tsv"):
    f = line.split(); hit[int(f[0])] = [int(x) for x in f[1:]]
by = collections.defaultdict(list)
for it in items:
    g = it["grams"]; n = len(g)
    h = [x for x in g if x in hit and sum(hit[x])]
    per = [sum(1 for x in g if x in hit and hit[x][b]) for b in range(3)]
    it.update(n=n, hit=len(h), rate=len(h) / n if n else None, per=per)
    by[it["set"]].append(it)
L = ["# D640 eval contamination (13-gram overlap vs training mix)", "",
     "Scan: token 13-grams (D640 8k tokenizer, sha 27ac228a) of each eval item vs every position of `train_{fineweb,tinystories,instruct}.bin`",
     "in `/Volumes/Vault/Tensor64/b-913l8-refresh/mix8k-v2` (manifest `tools/corpus_exposure_manifests/d640.json`: 139.2M retro + 11.72B general + 960.9M p2 tokens).",
     "Item overlap = share of the item's distinct 13-grams that occur anywhere in the training bins (question/answer/reference fields tokenized separately; P2 DEV = whole doc).",
     "Exact token match only (case/whitespace-sensitive); 64-bit hash, false-positive odds ~1e-4 total. Items under 13 tokens have no 13-grams (n/a).",
     "Reproduce: `contamination/prep_evals.py`, `scan.go`, `report.py` (scratch `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-eval-39`).",
     "t-train.38 benchmark subsets: not present at run time (none under `/Volumes/Vault/Tensor64/t-train38*`); add later.", "",
     "## Per eval set", "",
     "| set | items | w/ 13-grams | items >0% | items >=10% | items >50% | mean item overlap | pooled gram overlap | grams hit in retro / general / p2 |", "|---|---|---|---|---|---|---|---|---|"]
rm = []
for s, its in by.items():
    v = [i for i in its if i["n"]]
    gt = sum(i["n"] for i in v); gh = sum(i["hit"] for i in v)
    r = [i for i in v if i["rate"] > 0.5]
    L.append(f"| {s} | {len(its)} | {len(v)} | {sum(i['hit']>0 for i in v)} | {sum(i['rate']>=0.1 for i in v)} | {len(r)} | "
             f"{(sum(i['rate'] for i in v)/len(v) if v else 0)*100:.1f}% | {(gh/gt if gt else 0)*100:.1f}% | "
             + " / ".join(str(sum(i['per'][b] for i in v)) for b in range(3)) + " |")
    rm += [(s, i) for i in r]
L += ["", "## Items above 50% overlap (remove)", "", f"{len(rm)} items.", "", "| set | id | overlap | hit/grams | retro / general / p2 grams hit |", "|---|---|---|---|---|"]
for s, i in sorted(rm, key=lambda x: (x[0], -x[1]["rate"])):
    L.append(f"| {s} | {i['id']} | {i['rate']*100:.0f}% | {i['hit']}/{i['n']} | {' / '.join(map(str, i['per']))} |")
L += ["", "## Items with any overlap (<=50%), by set", ""]
for s, its in by.items():
    low = sorted([i for i in its if i["n"] and 0 < i["rate"] <= 0.5], key=lambda i: -i["rate"])
    if not low: continue
    L.append(f"- **{s}** ({len(low)}): " + ", ".join(f"{i['id']} {i['rate']*100:.0f}%" for i in low))
open(md, "w").write("\n".join(L) + "\n")
json.dump([{k: i[k] for k in ("set", "id", "ntok", "n", "hit", "rate", "per")} for i in items], open(md.replace(".md", ".items.json"), "w"))
