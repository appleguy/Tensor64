#!/usr/bin/env python3
"""Screen the EXISTING SmolTalk / UltraChat downloads (and optionally a clean_v4-style candidate) into a new
private SFT candidate set.  No download, no generation, no teacher text.

Gates (first failing gate is the attributed reason; all refusal-pattern names are also tallied "any match"):
  structure -> subsource exclusion -> system turn -> length -> refusal/safety/persona/red-team (refusal_filter.py)
  -> existing English / no-code / no-math / PII filter (filter_english_sft.filter_text, per dialogue AND per turn)
  -> contamination vs the 48 locked prompts + 700 factual-likelihood items (exact normalised phrase + 8-gram)
  -> external SmolTalk test first-prompt SHA lock -> exact dedup -> normalised first-prompt dedup.
Output rows follow the filter_english_sft.py schema so verify_clean_sft.py / compile_clean_sft.py apply unchanged.
Run with the private isolated venv (lingua + pyarrow).  Research-only; heuristic, not a guarantee.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import filter_english_sft as FE  # noqa: E402
import refusal_filter as RF  # noqa: E402

NONW = re.compile(r"[^a-z0-9]+")
EXCLUDED_SUBSOURCES = {"self-oss-instruct": "code_subsource", "apigen-80k": "code_subsource",
                       "numina-cot-100k": "math_subsource", "metamathqa-50k": "math_subsource"}
MAX_CHARS_TOTAL, MAX_CHARS_MSG, MAX_TURNS = 9000, 4500, 8
GRAM = 8
LANGS = "ENGLISH,SPANISH,FRENCH,GERMAN,ITALIAN,PORTUGUESE,DUTCH,RUSSIAN,UKRAINIAN,POLISH,SWEDISH,DANISH,BOKMAL,FINNISH,TURKISH,INDONESIAN,VIETNAMESE,TAGALOG,ARABIC,HINDI,CHINESE,JAPANESE,KOREAN,SWAHILI,AFRIKAANS,ALBANIAN,BASQUE,BOSNIAN,CATALAN,CROATIAN,CZECH,ESPERANTO,ESTONIAN,GREEK,HEBREW,HUNGARIAN,ICELANDIC,IRISH,LATIN,LATVIAN,LITHUANIAN,MALAY,MAORI,PERSIAN,ROMANIAN,SERBIAN,SLOVAK,SLOVENE,SOMALI,THAI,WELSH,YORUBA,ZULU".split(",")


def norm(s: str) -> str:
    return " ".join(NONW.sub(" ", s.lower()).split())


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def canonical(s: str) -> str:
    return unicodedata.normalize("NFC", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


# ---------------- contamination reference ----------------
def load_eval_reference(repo: Path) -> dict:
    q = []  # (source, text)
    for line in (repo / "experiments/t64_quality/eval_english_facts_128_v1.jsonl").open():
        r = json.loads(line)
        q.append(("locked48:" + r["id"], r["prompt"]))
    fl = repo / "experiments/t64_quality/factual_likelihood_v1"
    for fn in ("items_v1.jsonl", "freeform_v1.jsonl"):
        for line in (fl / fn).open():
            r = json.loads(line)
            q.append(("fl700:" + r["id"], r["question"]))
    phrases, grams = {}, {}
    for src, t in q:
        n = norm(t)
        w = n.split()
        if len(w) <= 12:
            phrases.setdefault(n, src)
        for i in range(len(w) - GRAM + 1):
            grams.setdefault(" ".join(w[i:i + GRAM]), src)
    byfirst = {}
    for ph, src in phrases.items():
        t = ph.split()
        byfirst.setdefault(t[0], []).append((t, src))
    return {"phrases": phrases, "grams": grams, "byfirst": byfirst, "n_questions": len(q)}


def contamination(messages, ref, ext_hashes):
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    if sha(canonical(first_user)) in ext_hashes:
        return "contam_external_smoltalk_test_prompt"
    byfirst = ref["byfirst"]
    for m in messages:
        w = norm(m["content"]).split()
        for i in range(len(w) - GRAM + 1):
            g = " ".join(w[i:i + GRAM])
            if g in ref["grams"]:
                return "contam_8gram_" + ref["grams"][g].split(":")[0]
        if m["role"] != "user":
            continue
        for i, x in enumerate(w):
            for ph, src in byfirst.get(x, ()):
                n = len(ph)
                if w[i:i + n] == ph and (n >= 4 or n == len(w)):
                    return "contam_exact_question_" + src.split(":")[0]
    return None


# ---------------- worker ----------------
_G = {}


class _EnglishStub:
    """Language detector stub: regex gates only (used for the joined-dialogue pass; every turn is later checked with lingua)."""
    def compute_language_confidence_values(self, s):
        from lingua import Language
        return [type("V", (), {"language": Language.ENGLISH, "value": 1.0})()]


def _init(repo, ext_path):
    from lingua import Language, LanguageDetectorBuilder
    _G["stub"] = _EnglishStub()
    _G["det"] = LanguageDetectorBuilder.from_languages(*(getattr(Language, x) for x in LANGS)).with_preloaded_language_models().build()
    _G["ref"] = load_eval_reference(Path(repo))
    _G["ext"] = {x.strip() for x in Path(ext_path).read_text().split() if x.strip()}


def screen(args):
    kind, line = args
    r = json.loads(line)
    if kind == "clean_v4":
        raw = r["messages"]
        sub = r.get("source")
    else:
        raw = r["messages"]
        sub = (r.get("provenance") or {}).get("subsource")
    refusal_any = []
    if sub in EXCLUDED_SUBSOURCES:
        return r, None, EXCLUDED_SUBSOURCES[sub] + ":" + sub, refusal_any
    try:
        msgs = [{"role": m["role"], "content": FE.norm(m["content"])} for m in raw]
    except Exception:
        return r, None, "malformed", refusal_any
    if any(m["role"] == "system" for m in msgs):
        return r, None, "system_turn", refusal_any
    if (len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant"
            or any(msgs[i]["role"] == msgs[i - 1]["role"] for i in range(1, len(msgs)))
            or any(m["role"] not in ("user", "assistant") or not m["content"] for m in msgs)):
        return r, None, "bad_structure", refusal_any
    if len(msgs) > MAX_TURNS:
        return r, None, "too_many_turns", refusal_any
    if sum(len(m["content"]) for m in msgs) > MAX_CHARS_TOTAL or any(len(m["content"]) > MAX_CHARS_MSG for m in msgs):
        return r, None, "too_long", refusal_any
    if sum(len(m["content"]) for m in msgs) < 90:
        return r, None, "too_short", refusal_any
    refusal_any = RF.dialogue_reasons(msgs)
    if refusal_any:
        return r, None, "refusal_filter:" + refusal_any[0], refusal_any
    content = "\n\n".join(m["content"] for m in msgs)
    # regex gates (code/math/PII/ASCII/foreign phrases) on the joined dialogue once, WITHOUT the costly language model ...
    fail = FE.filter_text(content, _G["stub"])
    if not fail:
        # ... then the full filter (incl. lingua on the message and each long paragraph) on EVERY turn
        for m in msgs:
            if sum(ch.isalpha() for ch in m["content"]) >= 45:
                fail = FE.filter_text(m["content"], _G["det"])
                if fail:
                    break
    if fail:
        return r, None, "english_code_math_filter:" + fail, refusal_any
    c = contamination(msgs, _G["ref"], _G["ext"])
    if c:
        return r, None, c, refusal_any
    return r, msgs, None, refusal_any


def lines_of(kind, path, limit=0):
    with open(path, encoding="utf-8") as f:
        for i, l in enumerate(f):
            if limit and i >= limit:
                break
            yield kind, l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True, help="kind:path with kind in smoltalk|ultrachat|clean_v4 (jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--external-test-hashes", type=Path, required=True)
    ap.add_argument("--exclude-jsonl", type=Path, action="append", default=[],
                    help="held-out candidate JSONL (e.g. clean_v4 heldout): its exact dialogues and normalised first prompts are "
                         "pre-seeded as duplicates so nothing from it can enter the new training split")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("immutable output exists")
    a.out.mkdir(parents=True, mode=0o700)
    paths = {}
    counts = collections.Counter()
    refusal_any_counts = collections.Counter()
    seen_exact, seen_first = set(), set()
    tok = collections.Counter()
    for ex in a.exclude_jsonl:
        for l in ex.open(encoding="utf-8"):
            rr = json.loads(l)
            seen_exact.add(sha(json.dumps(rr["messages"], sort_keys=True, ensure_ascii=False)))
            seen_first.add(norm(next(m["content"] for m in rr["messages"] if m["role"] == "user")))
    out_f = {"train": (a.out / "train_clean_sft.jsonl").open("x", encoding="utf8"),
             "heldout": (a.out / "heldout_clean_sft.jsonl").open("x", encoding="utf8")}
    dropped_samples = collections.defaultdict(list)
    kept_samples = []
    inputs = []
    for spec in a.input:
        kind, p = spec.split(":", 1)
        inputs.append((kind, Path(p)))
    with mp.Pool(a.workers, initializer=_init, initargs=(str(REPO), str(a.external_test_hashes))) as pool:
        for kind, path in inputs:
            n = 0
            for r, msgs, reason, ref_any in pool.imap(screen, lines_of(kind, path, a.limit), chunksize=64):
                n += 1
                if a.limit and n > a.limit:
                    break
                src = r.get("source_id") or r.get("source") or kind
                if kind != "clean_v4":
                    sub = (r.get("provenance") or {}).get("subsource")
                    src = f"{src}/{sub}" if sub and sub != src else src
                counts[(src, "examined")] += 1
                for nme in ref_any:
                    refusal_any_counts[nme] += 1
                if reason is None:
                    first = next(m["content"] for m in msgs if m["role"] == "user")
                    d = sha(json.dumps(msgs, sort_keys=True, ensure_ascii=False))
                    nf = norm(first)
                    if d in seen_exact:
                        reason = "duplicate_exact"
                    elif nf in seen_first:
                        reason = "duplicate_normalized_first_prompt"
                    else:
                        seen_exact.add(d)
                        seen_first.add(nf)
                if reason is not None:
                    counts[(src, reason)] += 1
                    if len(dropped_samples[reason.split(":")[0] if not reason.startswith("refusal_filter") else reason]) < 40:
                        dropped_samples[reason.split(":")[0] if not reason.startswith("refusal_filter") else reason].append(
                            {"id": r.get("id"), "reason": reason, "refusal_any": ref_any, "messages": [{"role": m["role"], "content": m["content"][:400]} for m in (r["messages"] if "messages" in r else [])]})
                    continue
                key = sha(norm(next(m["content"] for m in msgs if m["role"] == "user")))
                spl = "heldout" if int(key[:8], 16) % 20 == 0 else "train"
                rid = r.get("id")
                rec = {"id": rid, "source": src, "source_revision": r.get("source_revision", "n/a"),
                       "raw_file_sha256": "n/a", "source_group": key, "messages": msgs,
                       "assistant_only_loss": True, "filter_version": FE.RULE_VERSION,
                       "refusal_rule_version": RF.RULE_VERSION}
                out_f[spl].write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                counts[(src, "accepted_" + spl)] += 1
                tok[(spl, "chars")] += sum(len(m["content"]) for m in msgs)
                tok[(spl, "assistant_chars")] += sum(len(m["content"]) for m in msgs if m["role"] == "assistant")
                if len(kept_samples) < 400 and (counts[(src, "accepted_" + spl)] % 53 == 1):
                    kept_samples.append(rec)
    for f in out_f.values():
        f.close()
    files = {s: {"path": s + "_clean_sft.jsonl", "bytes": (a.out / (s + "_clean_sft.jsonl")).stat().st_size,
                 "sha256": FE.digest_file(a.out / (s + "_clean_sft.jsonl"))} for s in ("train", "heldout")}
    by_reason = collections.Counter()
    for (s, r), n in counts.items():
        by_reason[r] += n
    rep = {"schema": "tensor64-english-sft-admission-report-v1", "policy": FE.RULE_VERSION,
           "refusal_rule_version": RF.RULE_VERSION, "training_admission": "candidate_only_not_certified",
           "inputs": [{"kind": k, "path": str(p), "sha256": FE.digest_file(p)} for k, p in inputs],
           "exclude_jsonl_sha256": {str(x): FE.digest_file(x) for x in a.exclude_jsonl},
           "external_test_prompt_hashes_sha256": FE.digest_file(a.external_test_hashes),
           "screen_script_sha256": FE.digest_file(Path(__file__)),
           "refusal_filter_sha256": FE.digest_file(HERE / "refusal_filter.py"),
           "limits": {"max_chars_total": MAX_CHARS_TOTAL, "max_chars_msg": MAX_CHARS_MSG, "max_turns": MAX_TURNS},
           "counters": {f"{s}:{r}": n for (s, r), n in sorted(counts.items())},
           "totals_by_reason": dict(by_reason.most_common()),
           "refusal_pattern_any_match_counts": dict(refusal_any_counts.most_common()),
           "chars": {f"{s}:{k}": n for (s, k), n in tok.items()},
           "files": files, "source_license_review_required": True, "semantic_near_dedup_certified": False,
           "code_math_language_absence_certified": False, "heldout_contamination_certified": False}
    (a.out / "filter_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    (a.out / "review_dropped_samples.json").write_text(json.dumps(dropped_samples, indent=1, ensure_ascii=False))
    (a.out / "review_kept_samples.json").write_text(json.dumps(kept_samples, indent=1, ensure_ascii=False))
    print(json.dumps({"totals_by_reason": rep["totals_by_reason"], "refusal_any": rep["refusal_pattern_any_match_counts"]}, indent=1))


if __name__ == "__main__":
    main()
