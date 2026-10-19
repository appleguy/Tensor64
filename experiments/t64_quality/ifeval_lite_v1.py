#!/usr/bin/env python3
"""IFEval-lite-120: English, no code/math, verifiable-constraint prompts selected from the OFFICIAL IFEval input set
(google-research/instruction_following_eval, Apache-2.0, input_data.jsonl SHA-256 67ffeee0...) plus a stdlib re-implementation of the official
checkers for the selected instruction types (strict + loose, prompt- and instruction-level).

Selection (build): ASCII-only, <=70-word prompt, no URL, passes the repo's English/no-code/no-math regex gates (filter_english_sft.filter_text with a
language stub), every instruction type implemented here, and constraint magnitudes feasible for a tiny model with a <=128-token budget
(e.g. 'at least N words' only for N<=80).  120 prompts chosen greedily for instruction-type coverage (seed 20261016).
Deviations from the official checker (documented, small): sentence counting uses a regex splitter instead of nltk punkt; capital-word counting
uses a regex tokenizer instead of nltk word_tokenize; english_capital/lowercase skip the langdetect check (ASCII-only prompts).
Official semantics otherwise (regex flags, relation handling, loose-variant transformations).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

SUPPORTED = {
    "keywords:existence", "keywords:frequency", "keywords:forbidden_words", "keywords:letter_frequency",
    "length_constraints:number_words", "length_constraints:number_sentences", "length_constraints:number_paragraphs",
    "detectable_format:number_bullet_lists", "detectable_format:constrained_response", "detectable_format:number_highlighted_sections",
    "detectable_format:multiple_sections", "detectable_format:title", "combination:two_responses", "combination:repeat_prompt",
    "startend:end_checker", "startend:quotation", "change_case:capital_word_frequency", "change_case:english_capital",
    "change_case:english_lowercase", "punctuation:no_comma", "detectable_content:number_placeholders", "detectable_content:postscript",
}
OFFICIAL_SHA = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"


def _rel(count, relation, target):
    return count < target if relation == "less than" else count >= target


def _sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def check_one(iid, kw, prompt, response):
    r = response
    if iid == "keywords:existence":
        return all(re.search(k, r, re.IGNORECASE) for k in kw["keywords"])
    if iid == "keywords:frequency":
        return _rel(len(re.findall(kw["keyword"], r, re.IGNORECASE)), kw["relation"], kw["frequency"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", r, re.IGNORECASE) for w in kw["forbidden_words"])
    if iid == "keywords:letter_frequency":
        return _rel(r.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if iid == "length_constraints:number_words":
        return _rel(len(re.findall(r"\w+", r)), kw["relation"], kw["num_words"])
    if iid == "length_constraints:number_sentences":
        return _rel(len(_sentences(r)), kw["relation"], kw["num_sentences"])
    if iid == "length_constraints:number_paragraphs":
        paras = re.split(r"\s?\*\*\*\s?", r)
        n = len(paras)
        for i, p in enumerate(paras):
            if not p.strip():
                if i == 0 or i == len(paras) - 1:
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "detectable_format:number_bullet_lists":
        a = re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)
        b = re.findall(r"^\s*-.*$", r, flags=re.MULTILINE)
        return len(a) + len(b) == kw["num_bullets"]
    if iid == "detectable_format:constrained_response":
        return any(x in r for x in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if iid == "detectable_format:number_highlighted_sections":
        n = 0
        for h in re.findall(r"\*[^\n\*]*\*", r):
            if h.strip("*").strip():
                n += 1
        for h in re.findall(r"\*\*[^\n\*]*\*\*", r):
            if h.removeprefix("**").removesuffix("**").strip():
                n += 1
        return n >= kw["num_highlights"]
    if iid == "detectable_format:multiple_sections":
        secs = re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", r)
        return len(secs) - 1 >= kw["num_sections"]
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))
    if iid == "combination:two_responses":
        parts = r.split("******")
        valid = []
        for i, p in enumerate(parts):
            if not p.strip():
                if i != 0 and i != len(parts) - 1:
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if iid == "combination:repeat_prompt":
        return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "startend:end_checker":
        return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "startend:quotation":
        v = r.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"[A-Za-z0-9']+", r) if w.isupper()]
        return _rel(len(caps), kw["capital_relation"], kw["capital_frequency"])
    if iid == "change_case:english_capital":
        return r.isupper()
    if iid == "change_case:english_lowercase":
        return r.islower()
    if iid == "punctuation:no_comma":
        return "," not in r
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        low = r.lower()
        m = kw["postscript_marker"]
        pat = r"\s*p\.\s?p\.\s?s.*$" if m == "P.P.S" else (r"\s*p\.\s?s\..*$" if m == "P.S." else r"\s*" + m.lower() + r".*$")
        return bool(re.findall(pat, low, flags=re.MULTILINE))
    raise KeyError(iid)


def loose_variants(response):
    lines = response.split("\n")
    rm_first, rm_last = "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip()
    rm_both = "\n".join(lines[1:-1]).strip()
    base = [response, response.replace("*", ""), rm_first, rm_last, rm_both]
    return base + [x.replace("*", "") for x in (rm_first, rm_last, rm_both)]


def score(item, response):
    """Return dict with per-instruction strict/loose bools."""
    strict, loose = [], []
    for iid, kw in zip(item["instruction_id_list"], item["kwargs"]):
        kw = {k: v for k, v in kw.items() if v is not None}
        s = bool(response.strip()) and check_one(iid, kw, item["prompt"], response)
        l = bool(response.strip()) and any(v.strip() and check_one(iid, kw, item["prompt"], v) for v in loose_variants(response))
        strict.append(bool(s)); loose.append(bool(l))
    return {"strict": strict, "loose": loose}


def summarize(items, responses):
    ps = pl = isn = iln = itot = 0
    by = {}
    for it, resp in zip(items, responses):
        sc = score(it, resp)
        ps += all(sc["strict"]); pl += all(sc["loose"]); isn += sum(sc["strict"]); iln += sum(sc["loose"]); itot += len(sc["strict"])
        for iid, s in zip(it["instruction_id_list"], sc["strict"]):
            b = by.setdefault(iid, [0, 0]); b[0] += int(s); b[1] += 1
    n = len(items)
    return {"prompt_strict": round(ps / n, 4), "prompt_loose": round(pl / n, 4), "instruction_strict": round(isn / itot, 4),
            "instruction_loose": round(iln / itot, 4), "n_prompts": n, "n_instructions": itot,
            "by_instruction_strict": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by.items())}}


def feasible(iid, kw):
    kw = {k: v for k, v in kw.items() if v is not None}
    if iid == "length_constraints:number_words":
        return kw["num_words"] <= (150 if kw["relation"] == "less than" else 80)
    if iid == "length_constraints:number_sentences":
        return kw["num_sentences"] <= 8
    if iid == "length_constraints:number_paragraphs":
        return kw["num_paragraphs"] <= 3
    if iid == "detectable_format:number_bullet_lists":
        return kw["num_bullets"] <= 5
    if iid == "detectable_format:number_highlighted_sections":
        return kw["num_highlights"] <= 3
    if iid == "detectable_format:multiple_sections":
        return kw["num_sections"] <= 3
    if iid == "keywords:letter_frequency":
        return kw["let_frequency"] <= 30
    if iid == "keywords:frequency":
        return kw["frequency"] <= 4
    if iid == "detectable_content:number_placeholders":
        return kw["num_placeholders"] <= 4
    return True


def build(src: Path, out: Path, n=120, seed=20261016):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training_material" / "instruct"))
    import filter_english_sft as FE
    from lingua import Language

    class Stub:
        def compute_language_confidence_values(self, s):
            return [type("V", (), {"language": Language.ENGLISH, "value": 1.0})()]
    if hashlib.sha256(src.read_bytes()).hexdigest() != OFFICIAL_SHA:
        raise SystemExit("not the pinned official IFEval input_data.jsonl")
    cands = []
    for line in src.open():
        it = json.loads(line)
        p = it["prompt"]
        if (any(i not in SUPPORTED for i in it["instruction_id_list"]) or len(p.split()) > 70 or "http" in p or any(ord(c) > 127 for c in p)
                or not all(feasible(i, k) for i, k in zip(it["instruction_id_list"], it["kwargs"]))
                or FE.filter_text(p, Stub())):
            continue
        cands.append(it)
    rnd = random.Random(seed)
    rnd.shuffle(cands)
    cnt, chosen = {}, []
    pool = list(cands)
    while pool and len(chosen) < n:
        best = max(pool, key=lambda it: sum(1.0 / (1 + cnt.get(i, 0)) for i in it["instruction_id_list"]) / len(it["instruction_id_list"]) ** 0.5)
        pool.remove(best); chosen.append(best)
        for i in best["instruction_id_list"]:
            cnt[i] = cnt.get(i, 0) + 1
    chosen.sort(key=lambda it: it["key"])
    with out.open("w") as f:
        for it in chosen:
            f.write(json.dumps({"id": f"IFL-{it['key']}", **it, "source": "google-research/instruction_following_eval input_data.jsonl (Apache-2.0)"}) + "\n")
    print({"candidates": len(cands), "chosen": len(chosen), "instruction_counts": dict(sorted(cnt.items()))})


def build_ext(src: Path, out: Path | None = None, lite_fixture: Path | None = None):
    """Write all eligible official prompts not already present in the lite-120 fixture."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training_material" / "instruct"))
    import filter_english_sft as FE
    from lingua import Language

    if hashlib.sha256(src.read_bytes()).hexdigest() != OFFICIAL_SHA:
        raise SystemExit("not the pinned official IFEval input_data.jsonl")
    if lite_fixture is None:
        lite_fixture = Path(__file__).with_name("ifeval_en_lite_120_v1.jsonl")
    if out is None:
        out = Path(__file__).with_name("ifeval_en_ext_v1.jsonl")

    class Stub:
        def compute_language_confidence_values(self, s):
            return [type("V", (), {"language": Language.ENGLISH, "value": 1.0})()]

    lite = [json.loads(line) for line in lite_fixture.open()]
    lite_keys = {item["key"] for item in lite}
    pre_english = []
    cands = []
    for line in src.open():
        it = json.loads(line)
        p = it["prompt"]
        if (any(i not in SUPPORTED for i in it["instruction_id_list"]) or len(p.split()) > 70 or "http" in p or any(ord(c) > 127 for c in p)
                or not all(feasible(i, k) for i, k in zip(it["instruction_id_list"], it["kwargs"]))):
            continue
        pre_english.append(it)
        if FE.filter_text(p, Stub()):
            continue
        cands.append(it)

    chosen = [it for it in cands if it["key"] not in lite_keys]
    pre_english_ext = [it for it in pre_english if it["key"] not in lite_keys]
    chosen.sort(key=lambda it: it["key"])
    with out.open("w", encoding="utf-8") as f:
        for it in chosen:
            f.write(json.dumps({"id": f"IFX-{it['key']}", **it,
                                "source": "google-research/instruction_following_eval input_data.jsonl (Apache-2.0)"}) + "\n")

    def instruction_counts(items):
        counts = {}
        for item in items:
            for iid in item["instruction_id_list"]:
                counts[iid] = counts.get(iid, 0) + 1
        return dict(sorted(counts.items()))

    print({"eligible_before_english_code_math": len(pre_english), "ext_before_english_code_math": len(pre_english_ext),
           "eligible_after_all_gates": len(cands), "lite_rows": len(lite), "ext_rows": len(chosen),
           "lite_instruction_counts": instruction_counts(lite), "ext_instruction_counts": instruction_counts(chosen)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", nargs=2, metavar=("INPUT_DATA_JSONL", "OUT_JSONL"))
    ap.add_argument("--build-ext", metavar="INPUT_DATA_JSONL")
    a = ap.parse_args()
    if a.build:
        build(Path(a.build[0]), Path(a.build[1]))
    if a.build_ext:
        build_ext(Path(a.build_ext))
