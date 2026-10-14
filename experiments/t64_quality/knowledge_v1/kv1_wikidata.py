#!/usr/bin/env python3
"""knowledge_v1 step 1b: polite Wikidata API fetch for the most-linked Simple English Wikipedia entities.

Entities = top-N simplewiki articles by inbound wikilinks (kv1_simplewiki.py link_counts_ranked.json),
mapped to Wikidata via sitelink (wbgetentities sites=simplewiki). Pass 1 stores only core-property claims;
pass 2 fetches English labels for every referenced item. Serial requests, descriptive User-Agent,
maxlag=5, sleep between calls, resumable (append-only JSONL). Wikidata structured data is CC0.
Usage: kv1_wikidata.py RANKED.json OUTDIR [--n 100000]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import requests

API = "https://www.wikidata.org/w/api.php"
UA = "Tensor64-knowledge-v1/1.0 (research corpus build; contact scottgoodson@gmail.com) python-requests"
CORE = {
    "P31", "P279", "P17", "P36", "P569", "P570", "P19", "P20", "P106", "P571", "P576", "P131", "P50", "P61",
    "P361", "P1082", "P37", "P30", "P27", "P159", "P112", "P175", "P57", "P86", "P495", "P577", "P35", "P6",
    "P38", "P1376", "P138", "P178", "P176", "P364", "P407", "P2046", "P2044", "P22", "P25", "P26", "P69",
    "P108", "P463", "P641", "P166", "P1412", "P47", "P150", "P527", "P170", "P136", "P121", "P1056", "P282",
}
session = requests.Session(); session.headers["User-Agent"] = UA


def call(params, tries=8):
    p = dict(params, format="json", maxlag=5)
    for k in range(tries):
        try:
            r = session.get(API, params=p, timeout=60)
            if r.status_code in (429, 503) or (r.ok and "error" in r.json() and r.json()["error"].get("code") == "maxlag"):
                time.sleep(min(60, 5 * (k + 1))); continue
            r.raise_for_status()
            j = r.json()
            if "error" in j:
                raise RuntimeError(j["error"])
            return j
        except (requests.RequestException, ValueError):
            time.sleep(min(60, 3 * (k + 1)))
    raise RuntimeError("API failed after retries")


def reduce_claims(claims):
    out = {}
    for pid, stmts in claims.items():
        if pid not in CORE:
            continue
        good = [s for s in stmts if s.get("rank") != "deprecated" and s.get("mainsnak", {}).get("snaktype") == "value"]
        pref = [s for s in good if s.get("rank") == "preferred"]
        good = pref or good
        vals = []
        for s in good[:8]:
            dv = s["mainsnak"]["datavalue"]; v = dv["value"]; t = dv["type"]
            if t == "wikibase-entityid":
                vals.append({"q": v["id"]})
            elif t == "time":
                vals.append({"time": v["time"], "prec": v["precision"]})
            elif t == "quantity":
                u = v.get("unit", "1"); pt = None
                for q in s.get("qualifiers", {}).get("P585", []):
                    if q.get("snaktype") == "value":
                        pt = q["datavalue"]["value"]["time"]
                vals.append({"amount": v["amount"], "unit": u.rsplit("/", 1)[-1] if u != "1" else None, "pt": pt})
        if vals:
            out[pid] = vals
    return out


def done_set(path, key):
    s = set()
    if path.exists():
        for l in path.open(encoding="utf8"):
            try:
                s.add(json.loads(l)[key])
            except Exception:
                pass
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ranked"); ap.add_argument("outdir")
    ap.add_argument("--n", type=int, default=100000); ap.add_argument("--sleep", type=float, default=0.4)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    ranked = json.loads(Path(a.ranked).read_text(encoding="utf8"))[: a.n]
    titles = [t for t, _ in ranked]; rank = {t: i for i, (t, _) in enumerate(ranked)}
    ent_path = out / "wd_entities.jsonl"
    done = done_set(ent_path, "title")
    todo = [t for t in titles if t not in done]
    print(f"pass1: {len(todo)} titles to fetch ({len(done)} done)", flush=True)
    with ent_path.open("a", encoding="utf8") as fo:
        for i in range(0, len(todo), 50):
            batch = todo[i:i + 50]
            j = call({"action": "wbgetentities", "sites": "simplewiki", "titles": "|".join(batch),
                      "props": "claims|labels|descriptions|sitelinks", "sitefilter": "simplewiki",
                      "languages": "en"})
            seen = set()
            for e in j.get("entities", {}).values():
                if "missing" in e:
                    continue
                title = e.get("sitelinks", {}).get("simplewiki", {}).get("title")
                if title is None:
                    continue
                seen.add(title)
                fo.write(json.dumps({"title": title, "qid": e.get("id"),
                                     "label": e.get("labels", {}).get("en", {}).get("value"),
                                     "desc": e.get("descriptions", {}).get("en", {}).get("value"),
                                     "claims": reduce_claims(e.get("claims", {}))}, ensure_ascii=False) + "\n")
            for t in batch:
                if t not in seen:
                    fo.write(json.dumps({"title": t, "qid": None}) + "\n")  # unresolved/missing marker
            fo.flush()
            if (i // 50) % 20 == 0:
                print(i, len(todo), time.strftime("%H:%M:%S"), flush=True)
            time.sleep(a.sleep)
    print("pass1 done", flush=True)


if __name__ == "__main__":
    main()
