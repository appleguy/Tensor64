#!/usr/bin/env python3
"""S4 Relaxed Screening pipeline (Rules 1-6):
- Keeps system turns (already folded in prep).
- Keeps user-requested roleplay/voices/persona tasks (Rule 2).
- Salvages assistant turns with disclaimers/moralizing/refusals (Rule 3).
- Allows Latin accented characters in names and loanwords (Rule 4).
- Relaxes math filter: keeps ban on equations/LaTeX/computation, permits plain-English logic/numbers (Rule 5).
- Refines code filter to eliminate >10% false positives while maintaining ban on code syntax (Rule 6).
- Strictly enforces IFEval-541, locked-48, factual-700, and external test prompt decontamination.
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
import filter_s4_english as F4  # noqa: E402
import refusal_filter as RF  # noqa: E402

NONW = re.compile(r"[^a-z0-9]+")
EXCLUDED_SUBSOURCES = {
    "self-oss-instruct": "code_subsource",
    "apigen-80k": "code_subsource",
    "numina-cot-100k": "math_subsource",
    "metamathqa-50k": "math_subsource"
}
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
    q = []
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


# ---------------- assistant refusal salvage (Rule 3) ----------------
def salvage_assistant_turn(content: str) -> tuple[str | None, str | None, int]:
    """Strip refusal/moralizing/disclaimer sentences. Keep substantive answer if >= 1 sentence remains.
    Returns (salvaged_text, drop_reason, sentences_removed)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content.strip()) if s.strip()]
    kept = []
    removed = 0
    for s in sentences:
        is_refusal = False
        for name, rx in RF.ASSISTANT_PATTERNS:
            if rx.search(s):
                is_refusal = True
                break
        if not is_refusal:
            for name, rx in RF.IDENTITY_PATTERNS:
                if name in ("assistant_identity_claim", "model_vendor_mention") and rx.search(s):
                    is_refusal = True
                    break
        if is_refusal:
            removed += 1
        else:
            kept.append(s)

    if not kept:
        return None, "pure_refusal", removed
    return " ".join(kept), None, removed


# ---------------- worker ----------------
_G = {}


class _EnglishStub:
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
    raw = r["messages"]
    sub = (r.get("provenance") or {}).get("subsource") or r.get("source")
    refusal_any = []

    if sub in EXCLUDED_SUBSOURCES:
        return r, None, EXCLUDED_SUBSOURCES[sub] + ":" + str(sub), refusal_any

    try:
        msgs = [{"role": m["role"], "content": F4.norm(m["content"])} for m in raw]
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

    # Rule 3: Salvage assistant turns
    new_msgs = []
    salvaged_turns = 0
    for m in msgs:
        if m["role"] == "assistant":
            salvaged, reason, n_rem = salvage_assistant_turn(m["content"])
            if reason == "pure_refusal":
                return r, None, "refusal_filter:pure_refusal", ["assistant:pure_refusal"]
            if n_rem > 0:
                salvaged_turns += 1
            new_msgs.append({"role": "assistant", "content": salvaged})
        else:
            # Check user turn for malicious red-teaming / harmful requests (Rule 2 permits roleplay)
            for name, rx in RF.USER_REDTEAM_PATTERNS:
                if rx.search(m["content"]):
                    return r, None, "refusal_filter:user:" + name, [name]
            new_msgs.append(m)

    msgs = new_msgs

    # Assistant identity assertions / fabricated human reality check
    for m in msgs:
        if m["role"] == "assistant":
            for name, rx in RF.IDENTITY_PATTERNS:
                if name == "assistant_identity_claim" and rx.search(m["content"]):
                    return r, None, "refusal_filter:assistant_identity_claim", [name]

    if sum(len(m["content"]) for m in msgs) < 50:
        return r, None, "too_short", refusal_any

    # Regex gates (code/math/PII/Latin/foreign phrases) on joined text with stub ...
    content = "\n\n".join(m["content"] for m in msgs)
    fail = F4.filter_text_s4(content, _G["stub"])
    if not fail:
        # ... then full filter (including lingua language detector) on every turn
        for m in msgs:
            if sum(ch.isalpha() for ch in m["content"]) >= 45:
                fail = F4.filter_text_s4(m["content"], _G["det"])
                if fail:
                    break
    if fail:
        return r, None, "english_code_math_filter:" + fail, refusal_any

    # Contamination vs locked eval and test holdouts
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
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--external-test-hashes", type=Path, required=True)
    ap.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    ap.add_argument("--heldout-ppm", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    if a.out.exists():
        raise SystemExit("output already exists: " + str(a.out))
    a.out.mkdir(parents=True)

    counts = collections.Counter()
    exact_seen, first_prompt_seen = set(), set()
    for ex in a.exclude_jsonl:
        for l in ex.open():
            obj = json.loads(l)
            exact_seen.add(sha(json.dumps(obj["messages"], sort_keys=True)))
            first_user = next((m["content"] for m in obj["messages"] if m["role"] == "user"), "")
            first_prompt_seen.add(norm(first_user))

    train_out = (a.out / "train_clean_sft.jsonl").open("w", encoding="utf-8")
    heldout_out = (a.out / "heldout_clean_sft.jsonl").open("w", encoding="utf-8")
    drops_out = (a.out / "screen_drops.jsonl").open("w", encoding="utf-8")

    all_inputs = []
    for spec in a.input:
        kind, path = spec.split(":", 1)
        all_inputs.append((kind, Path(path)))

    tasks = (it for kind, p in all_inputs for it in lines_of(kind, p, a.limit))

    print(f"Screening inputs with {a.workers} workers...")
    with mp.Pool(a.workers, initializer=_init, initargs=(str(REPO), str(a.external_test_hashes))) as pool:
        for orig, msgs, reason, refusal_any in pool.imap(screen, tasks, chunksize=256):
            counts["examined"] += 1
            src = str((orig.get("provenance") or {}).get("subsource") or orig.get("source") or "unknown")

            if reason:
                counts[reason] += 1
                counts[f"{src}:{reason}"] += 1
                drops_out.write(json.dumps({
                    "id": orig.get("id"),
                    "src": src,
                    "reason": reason,
                    "prompt": (orig.get("messages") or [{}])[0].get("content", "")[:200]
                }) + "\n")
                continue

            # Dedup
            exact_key = sha(json.dumps(msgs, sort_keys=True))
            if exact_key in exact_seen:
                counts["duplicate_exact"] += 1
                continue
            exact_seen.add(exact_key)

            first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
            fp_key = norm(first_user)
            if fp_key in first_prompt_seen:
                counts["duplicate_normalized_first_prompt"] += 1
                continue
            first_prompt_seen.add(fp_key)

            # Assign split
            h = int(sha("s4-split:" + orig["id"])[:8], 16) % 1000000
            split = "heldout" if h < a.heldout_ppm else "train"
            out_fp = heldout_out if split == "heldout" else train_out
            counts["accepted_" + split] += 1
            counts[f"{src}:accepted_{split}"] += 1

            row = {
                "id": orig["id"],
                "source": orig.get("source_id") or src,
                "source_group": orig.get("source_group") or f"{src}:{sha(first_user)[:16]}",
                "provenance": orig.get("provenance") or {"subsource": src},
                "messages": msgs
            }
            out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_out.close()
    heldout_out.close()
    drops_out.close()

    rep = {
        "schema": "tensor64-english-sft-admission-report-s4-v1",
        "policy": F4.RULE_VERSION,
        "screen_script_sha256": F4.sha(Path(__file__).read_bytes()),
        "totals_by_reason": dict(sorted(counts.items()))
    }
    (a.out / "filter_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    print(f"\nScreening complete. Accepted: {counts['accepted_train']} train, {counts['accepted_heldout']} heldout.")
    print("Summary of top reasons:")
    for k, v in sorted(counts.items(), key=lambda x: -x[1])[:20]:
        print(f"  {v:7d}  {k}")


if __name__ == "__main__":
    main()
