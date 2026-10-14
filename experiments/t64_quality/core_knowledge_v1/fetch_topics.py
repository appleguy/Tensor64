#!/usr/bin/env python3
"""Fetch Wikipedia Vital Articles Level 4 (superset of L1-3) titles, pin revision ids, split train/eval."""
import json, re, random, sys, time, urllib.parse, urllib.request, hashlib, datetime, os
UA = "Tensor64-research/1.0 (scottgoodson@gmail.com)"
API = "https://en.wikipedia.org/w/api.php"
def api(**p):
    p["format"] = "json"
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(p), headers={"User-Agent": UA})
    return json.load(urllib.request.urlopen(req, timeout=60))
SKIP = re.compile(r"Article alerts|Draft|draft|Removed|Candidates|Nav bar|Sandbox|/Level 4/$")
def main(outdir, seed=64, eval_frac=0.15):
    pages, cont = [], {}
    while True:
        r = api(action="query", list="allpages", apprefix="Vital articles/Level 4/", apnamespace=4, aplimit=500, **cont)
        pages += [p["title"] for p in r["query"]["allpages"]]
        if "continue" in r: cont = r["continue"]
        else: break
    pages = [p for p in pages if not SKIP.search(p)]
    topics, revs = {}, {}
    for pg in pages:
        r = api(action="query", prop="revisions", rvprop="content|ids", rvslots="main", titles=pg)
        rev = next(iter(r["query"]["pages"].values()))["revisions"][0]
        txt = rev["slots"]["main"]["*"]
        revs[pg] = rev["revid"]
        n0 = len(topics)
        for line in txt.splitlines():
            m = re.match(r"^[#*]+.*?\[\[([^\]\|#:]+)", line)
            if m and m.group(1).strip():
                topics.setdefault(m.group(1).strip(), pg)
        print(pg, rev["revid"], len(topics) - n0, file=sys.stderr)
        time.sleep(0.2)
    titles = sorted(topics)
    rnd = random.Random(seed)
    shuffled = titles[:]; rnd.shuffle(shuffled)
    ev = set(shuffled[:round(len(titles) * eval_frac)])
    os.makedirs(outdir, exist_ok=True)
    meta = {"source": "https://en.wikipedia.org/wiki/Wikipedia:Vital_articles/Level_4", "fetched_utc": datetime.datetime.utcnow().isoformat() + "Z",
            "subpage_revisions": revs, "n_topics": len(titles), "n_eval": len(ev), "seed": seed, "eval_frac": eval_frac,
            "titles_sha256": hashlib.sha256("\n".join(titles).encode()).hexdigest()}
    with open(f"{outdir}/topics_all.jsonl", "w") as f:
        for i, t in enumerate(titles):
            f.write(json.dumps({"id": i, "title": t, "section": topics[t].split("/Level 4/")[-1], "split": "eval" if t in ev else "train"}) + "\n")
    open(f"{outdir}/topics_train.txt", "w").write("\n".join(t for t in titles if t not in ev) + "\n")
    open(f"{outdir}/topics_eval_only.txt", "w").write("\n".join(t for t in titles if t in ev) + "\n")
    json.dump(meta, open(f"{outdir}/topics_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "subpage_revisions"}))
if __name__ == "__main__": main(sys.argv[1])
