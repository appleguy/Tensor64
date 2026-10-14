#!/usr/bin/env python3
"""Build factual_likelihood_v1 item sets (MC ~600 + 100 free-form) from pinned open datasets.

Stage 1  candidates : parquet files (see SOURCES) -> factual_likelihood_v1/candidates.jsonl (+ SOURCES.json with sha256)
Stage 2  finalize   : candidates + contamination hit list (screen_factual_items_contamination_v1.py) -> items_v1.jsonl,
                      freeform_v1.jsonl, selection_receipt.json
Seeded (1996), deterministic. English only, no code. Choices that refer to other choices are dropped.
"""
import argparse, hashlib, json, random, re, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factual_likelihood_handwritten_v1 as hw  # noqa: E402

OUT = HERE / "factual_likelihood_v1"
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
REV = {"allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453", "allenai/openbookqa": "388097ea7776314e93a529163e0fea805b8a6454",
       "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe", "tau/commonsense_qa": "94630fe30dad47192a8546eb75f094926d47e155"}
LICENSE = {"allenai/ai2_arc": "CC-BY-SA-4.0", "allenai/openbookqa": "Apache-2.0 (github.com/allenai/OpenBookQA; HF card says unknown)",
           "cais/mmlu": "MIT", "tau/commonsense_qa": "MIT"}
FILES = {  # local name -> (repo, path in repo)
    "arc_easy_test.parquet": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
    "obqa_test.parquet": ("allenai/openbookqa", "main/test-00000-of-00001.parquet"),
    "csqa_val.parquet": ("tau/commonsense_qa", "data/validation-00000-of-00001.parquet"),
    **{f"mmlu_{s}.parquet": ("cais/mmlu", f"{s}/test-00000-of-00001.parquet") for s in
       ["high_school_geography", "high_school_world_history", "high_school_us_history", "high_school_european_history",
        "high_school_biology", "high_school_physics", "high_school_chemistry", "elementary_mathematics",
        "high_school_government_and_politics", "miscellaneous"]},
}
BAD_CHOICE = re.compile(r"\b(above|both|none of|neither|all of the|any of the)\b", re.I)
BAD_Q = re.compile(r"passage|excerpt|following (quote|statement|text|map|cartoon|image|source)|the (map|image|cartoon|figure|graph|table)|\.\.\.|according to the|from the", re.I)
WORD = re.compile(r"[a-z]+")
CATS = ["science", "geography", "history", "everyday", "language", "arithmetic"]
PER_CAT = 100


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mk(cat, src, sid, q, choices, ans):
    return {"category": cat, "source": src, "source_id": sid, "question": q.strip(), "choices": [str(c).strip() for c in choices], "answer_index": int(ans)}


def ok(q, cs, maxq=300, maxc=110):
    return (2 <= len(cs) <= 5 and len(q) <= maxq and all(0 < len(c) <= maxc for c in cs) and len(set(norm(c) for c in cs)) == len(cs)
            and not any(BAD_CHOICE.search(c) for c in cs) and not BAD_Q.search(q))


def load(raw, name):
    return pd.read_parquet(Path(raw) / name)


def candidates(raw):
    rng = random.Random(1996)
    items = []
    d = load(raw, "arc_easy_test.parquet")
    for r in d.itertuples():
        labs, txt = list(r.choices["label"]), list(r.choices["text"])
        if r.answerKey in labs and ok(r.question, txt):
            items.append(mk("science", "ARC-Easy/test", r.id, r.question, txt, labs.index(r.answerKey)))
    d = load(raw, "obqa_test.parquet")
    for r in d.itertuples():
        labs, txt = list(r.choices["label"]), list(r.choices["text"])
        if ok(r.question_stem, txt):
            items.append(mk("science", "OpenBookQA/main/test", r.id, r.question_stem, txt, labs.index(r.answerKey)))
    d = load(raw, "csqa_val.parquet")
    for r in d.itertuples():
        labs, txt = list(r.choices["label"]), list(r.choices["text"])
        if ok(r.question, txt):
            items.append(mk("everyday", "CommonsenseQA/validation", r.id, r.question, txt, labs.index(r.answerKey)))
    mm = {"high_school_geography": "geography", "high_school_world_history": "history", "high_school_us_history": "history",
          "high_school_european_history": "history", "high_school_government_and_politics": "history",
          "high_school_biology": "science", "high_school_physics": "science", "high_school_chemistry": "science",
          "elementary_mathematics": "arithmetic", "miscellaneous": "everyday"}
    for s, cat in mm.items():
        d = load(raw, f"mmlu_{s}.parquet")
        for i, r in enumerate(d.itertuples()):
            q, txt = r.question, list(r.choices)
            if not ok(q, txt):
                continue
            if cat == "arithmetic" and not (len(WORD.findall(q.lower())) >= 12 and re.search(r"\d", q + " ".join(txt))):
                continue  # word problems only
            if s in ("high_school_physics", "high_school_chemistry") and re.search(r"\d.*\d", q):
                continue  # drop calculation-heavy science
            items.append(mk(cat, f"MMLU/{s}/test", f"{s}-{i}", q, txt, r.answer))
    for cat, rows in (("language", hw.language_items()), ("geography", hw.GEOGRAPHY), ("history", hw.HISTORY)):
        for i, (q, c, dd) in enumerate(rows):
            ch = [c] + list(dd)
            rr = random.Random(f"{cat}{i}")
            rr.shuffle(ch)
            items.append(mk(cat, "handwritten_CC0", f"{cat}-{i}", q, ch, ch.index(c)))
    # dedupe by normalized question + first choice set; assign ids
    seen, out = set(), []
    for it in items:
        k = norm(it["question"]) + "|" + "|".join(sorted(norm(c) for c in it["choices"]))
        if k in seen:
            continue
        seen.add(k)
        it["norm_question"] = norm(it["question"])
        out.append(it)
    # OBQA is science/everyday mixed; keep as science. Cap candidates per category at 260 (seeded) for screening speed.
    final = []
    for cat in CATS:
        c = [x for x in out if x["category"] == cat]
        hand = [x for x in c if x["source"] == "handwritten_CC0"]
        rest = [x for x in c if x["source"] != "handwritten_CC0"]
        rng.shuffle(rest)
        final += hand + rest[: max(0, 260 - len(hand))]
    for i, it in enumerate(final):
        it["id"] = f"FL1-{i:04d}"
    OUT.mkdir(exist_ok=True)
    with open(OUT / "candidates.jsonl", "w") as f:
        for it in final:
            f.write(json.dumps(it) + "\n")
    srcs = [{"local": n, "url": HF.format(repo=repo, rev=REV[repo], path=p), "repo": repo, "revision": REV[repo], "license": LICENSE[repo],
             "sha256": sha(Path(raw) / n)} for n, (repo, p) in FILES.items()]
    (OUT / "SOURCES.json").write_text(json.dumps({"datasets": srcs, "excluded": {
        "SciQ": "CC-BY-NC-3.0 (non-commercial) - not permissive", "PIQA": "no hosted data files at pinned HF revision (script only), licence unstated - skipped"},
        "handwritten": "experiments/t64_quality/factual_likelihood_handwritten_v1.py (CC0, repo-authored)"}, indent=1))
    print({c: sum(1 for x in final if x["category"] == c) for c in CATS}, len(final))


def finalize(hits_path):
    hits = json.loads(Path(hits_path).read_text())
    cands = [json.loads(l) for l in open(OUT / "candidates.jsonl")]
    # Re-derive drops from the recorded per-item hit stats with the final rule (screen_...reason_hit); locked-48 drops kept as recorded.
    from screen_factual_items_contamination_v1 import reason_hit
    drop = {h["id"]: h["reason"] for h in hits["dropped"] if "locked48" in h["reason"]}
    for it in cands:
        for name, rec in hits["stats"].get(it["id"], {}).items():
            if reason_hit(len(it["norm_question"].split()), rec):
                drop[it["id"]] = (drop.get(it["id"], "") + ";" if it["id"] in drop else "") + name
    rng = random.Random(1996)
    keep, counts = [], {}
    for cat in CATS:
        c = [x for x in cands if x["category"] == cat]
        surv = [x for x in c if x["id"] not in drop]
        hand = [x for x in surv if x["source"] == "handwritten_CC0"]
        rest = [x for x in surv if x["source"] != "handwritten_CC0"]
        rng.shuffle(rest)
        take = (hand + rest) if cat == "language" else (rest[: PER_CAT - min(len(hand), 40)] + hand[:40])
        take = take[:PER_CAT]
        keep += take
        counts[cat] = {"candidates": len(c), "dropped_contaminated": len(c) - len(surv), "kept": len(take)}
    keep.sort(key=lambda x: x["id"])
    # free-form subset: short answers to real questions
    quota = {"science": 25, "geography": 20, "history": 15, "everyday": 20, "language": 20}
    ff = []
    for cat, n in quota.items():
        pool = [x for x in keep if x["category"] == cat and x["question"].endswith("?") and len(x["choices"][x["answer_index"]].split()) <= 5]
        rng.shuffle(pool)
        ff += pool[:n]
    ff.sort(key=lambda x: x["id"])
    OUT.joinpath("items_v1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keep))
    OUT.joinpath("freeform_v1.jsonl").write_text("".join(json.dumps({"id": x["id"], "category": x["category"], "question": x["question"],
                                                                         "reference": x["choices"][x["answer_index"]]}) + "\n" for x in ff))
    chance = sum(1 / len(x["choices"]) for x in keep) / len(keep)
    rec = {"counts": counts, "mc_items": len(keep), "freeform_items": len(ff), "chance_accuracy": chance,
           "dropped": drop, "items_sha256": sha(OUT / "items_v1.jsonl"), "freeform_sha256": sha(OUT / "freeform_v1.jsonl")}
    OUT.joinpath("selection_receipt.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "dropped"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("candidates"); a.add_argument("--raw-dir", required=True)
    b = sp.add_parser("finalize"); b.add_argument("--hits", required=True)
    n = ap.parse_args()
    candidates(n.raw_dir) if n.cmd == "candidates" else finalize(n.hits)
