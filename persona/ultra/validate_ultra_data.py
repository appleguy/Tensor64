#!/usr/bin/env python3
"""Validate Ultra persona eval/training data against persona/ultra/DATA_CONTRACT.md (stdlib only).

Usage: python3 persona/ultra/validate_ultra_data.py [--root persona/ultra]
Prints PASS and exits 0 when every hard rule holds; otherwise lists errors and exits 1.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import sys

DOMAINS = {"ultra_self", "n64_games", "nintendo_family", "rivalry_sega", "web_pc_2002", "kid_culture_2002",
           "encarta", "out_of_era", "smalltalk_play"}
CATEGORIES = {"knowledge", "persona", "rivalry", "out_of_era", "smalltalk", "expand_request"}
SHORT_WORDS, EXPANDED_WORDS, MAX_WORDS = 45, 120, 150

BANNED = re.compile("|".join([
    r"\bas an? (ai|artificial intelligence|language model|ai assistant|virtual assistant|chatbot)\b",
    r"\b(language model|my training data|my programming|knowledge cutoff|openai|chatgpt|anthropic|claude)\b",
    r"\bi (cannot|can't|am unable to|'m unable to|am not able to)\b",
    r"\bi (do not|don't) have (personal|feelings|emotions|opinions)\b",
    r"\b(i'?m sorry, but|i apologi[sz]e)\b",
    r"\b(consult (a|your) (doctor|professional|physician)|it is important to note)\b",
]), re.IGNORECASE)
POST_2002 = re.compile(r"\b(iphone|ipad|youtube|facebook|myspace|twitter|tiktok|instagram|snapchat|netflix streaming|"
                       r"smartphone|wii|nintendo ds|nintendo switch|xbox 360|xbox one|ps3|ps4|ps5|playstation [345]|"
                       r"gba sp|game boy advance sp|wi-?fi|bluetooth|android|emoji|selfie|hashtag)\b", re.IGNORECASE)
MARKDOWN = re.compile(r"\*\*|^\s*#|```|\|\s*:?-{3}", re.MULTILINE)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")


def words(t: str) -> list:
    return re.findall(r"[A-Za-z0-9']+", t)


def norm(t: str) -> str:
    return " ".join(w.lower() for w in words(t))


def shingles(t: str, n: int = 8) -> set:
    w = [x.lower() for x in words(t)]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def group_hit(text: str, groups: list) -> bool:
    low = text.lower()
    return all(any(alt.lower() in low for alt in g) for g in groups)


def load_jsonl(path: Path, errors: list) -> list:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            errors.append(f"{path.name}:{i}: invalid JSON ({e})")
    return rows


class Checker:
    def __init__(self, root: Path):
        self.root = root
        self.errors: list = []
        self.warnings: list = []
        self.topics: dict = {}
        self.prompts: dict = {}
        self.stats = collections.Counter()

    def err(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def assistant_text(self, where: str, text: str, domain: str, limit: int) -> None:
        n = len(words(text))
        if n > limit:
            self.err(where, f"assistant text {n} words > {limit}")
        if BANNED.search(text):
            self.err(where, f"banned assistant phrase: {BANNED.search(text).group(0)!r}")
        if MARKDOWN.search(text):
            self.err(where, "markdown in assistant text")
        if EMOJI.search(text):
            self.err(where, "emoji in assistant text")
        if domain != "out_of_era" and POST_2002.search(text):
            self.err(where, f"post-2002 term outside out_of_era: {POST_2002.search(text).group(0)!r}")

    def user_prompt(self, where: str, text: str) -> None:
        key = norm(text)
        if len(key.split()) >= 4 and key in self.prompts:
            self.err(where, f"duplicate user prompt (also {self.prompts[key]})")
        self.prompts.setdefault(key, where)

    def topic_ok(self, where: str, tid: str, allowed: set) -> None:
        t = self.topics.get(tid)
        if t is None:
            self.err(where, f"unknown topic {tid}")
        elif t["split"] not in allowed:
            self.err(where, f"topic {tid} has split {t['split']}, allowed {sorted(allowed)}")

    def check_topics(self) -> None:
        p = self.root / "topics.jsonl"
        if not p.exists():
            self.err("topics.jsonl", "missing")
            return
        for r in load_jsonl(p, self.errors):
            w = f"topics:{r.get('topic_id')}"
            if not re.fullmatch(r"T\d{4}", str(r.get("topic_id", ""))):
                self.err(w, "bad topic_id")
            if r.get("domain") not in DOMAINS:
                self.err(w, f"bad domain {r.get('domain')}")
            if r.get("split") not in {"train", "eval", "shared"}:
                self.err(w, "bad split")
            if r.get("split") == "shared" and r.get("domain") not in {"ultra_self", "smalltalk_play"}:
                self.err(w, "only ultra_self/smalltalk_play topics may be shared")
            if r.get("topic_id") in self.topics:
                self.err(w, "duplicate topic_id")
            self.topics[r.get("topic_id")] = r
        self.stats["topics"] = len(self.topics)

    def check_dialog(self, w: str, r: dict, allowed: set, is_eval: bool) -> None:
        for tid in r.get("topic_ids", []):
            self.topic_ok(w, tid, allowed)
        if r.get("domain") not in DOMAINS:
            self.err(w, f"bad domain {r.get('domain')}")
        turns = r.get("turns", [])
        if len(turns) < 2 or turns[0].get("role") != "user" or turns[-1].get("role") != "assistant":
            self.err(w, "turns must start with user and end with assistant")
        for i, t in enumerate(turns):
            if t.get("role") != ("user" if i % 2 == 0 else "assistant"):
                self.err(w, f"turn {i} role breaks alternation")
            elif t["role"] == "user":
                if i == 0 and not is_eval:
                    self.user_prompt(f"{w}#t{i}", t.get("content", ""))
            else:
                self.assistant_text(f"{w}#t{i}", t.get("content", ""), r.get("domain"), MAX_WORDS)
                n = len(words(t.get("content", "")))
                self.stats["assistant_turns"] += 1
                self.stats["assistant_expanded"] += n > SHORT_WORDS
        for pr in r.get("probes", []) if is_eval else []:
            k = pr.get("turn")
            if not isinstance(k, int) or k >= len(turns) or turns[k].get("role") != "assistant":
                self.err(w, f"probe turn {k} is not an assistant turn")
            elif not group_hit(turns[k]["content"], pr.get("must_include", [])):
                self.err(w, f"gold turn {k} fails its own probe")
        if not is_eval and "probes" in r:
            self.err(w, "probes only belong in eval sessions")

    def eval_ready(self) -> None:
        """Strict opt-in gate for Phase A, distinct from validating partial shards."""
        required = {"topics": 720, "eval_single": 360, "eval_mc": 270, "eval_sessions": 54}
        for key, lower_bound in required.items():
            actual = self.stats.get(key, 0)
            if actual < lower_bound:
                self.err("eval_readiness", f"{key} has {actual} records; need at least {lower_bound}")
        # Any required file absence must be flagged even if a stub reports counts.
        for rel in ("topics.jsonl", "eval/ultra_eval_single.jsonl", "eval/ultra_eval_mc.jsonl",
                    "eval/ultra_eval_sessions.jsonl", "eval/JUDGE_RUBRIC.md"):
            if not (self.root / rel).is_file():
                self.err("eval_readiness", f"missing {rel}")

    def run(self) -> None:
        self.check_topics()
        eval_allowed, train_allowed = {"eval", "shared"}, {"train", "shared"}
        eval_shingles = set()

        p = self.root / "eval/ultra_eval_single.jsonl"
        for r in load_jsonl(p, self.errors) if p.exists() else []:
            w = f"single:{r.get('id')}"
            self.topic_ok(w, r.get("topic_id"), eval_allowed)
            if r.get("category") not in CATEGORIES:
                self.err(w, f"bad category {r.get('category')}")
            lim = SHORT_WORDS if r.get("length_class") == "short" else EXPANDED_WORDS if r.get("length_class") == "expanded" else None
            if lim is None:
                self.err(w, "bad length_class")
                lim = MAX_WORDS
            dom = "out_of_era" if r.get("category") == "out_of_era" else r.get("domain")
            self.assistant_text(w, r.get("gold_answer", ""), dom, lim)
            groups = r.get("must_include", [])
            if not (1 <= len(groups) <= 3) or not all(isinstance(g, list) and g for g in groups):
                self.err(w, "must_include must be 1-3 non-empty synonym groups")
            elif not group_hit(r.get("gold_answer", ""), groups):
                self.err(w, "gold_answer fails its own must_include")
            self.user_prompt(w, r.get("prompt", ""))
            eval_shingles |= shingles(r.get("gold_answer", "")) | shingles(r.get("prompt", ""))
            self.stats["eval_single"] += 1

        p = self.root / "eval/ultra_eval_mc.jsonl"
        for r in load_jsonl(p, self.errors) if p.exists() else []:
            w = f"mc:{r.get('id')}"
            self.topic_ok(w, r.get("topic_id"), eval_allowed)
            ch = r.get("choices", [])
            if len(ch) != 4 or len({c.lower() for c in ch}) != 4 or any(len(words(c)) > 8 for c in ch):
                self.err(w, "need 4 distinct choices of <= 8 words")
            if r.get("answer_index") not in (0, 1, 2, 3):
                self.err(w, "answer_index must be 0-3")
            self.user_prompt(w, r.get("question", ""))
            eval_shingles |= shingles(r.get("question", ""))
            self.stats["eval_mc"] += 1
        if self.stats["eval_mc"]:
            idx = collections.Counter(r.get("answer_index") for r in load_jsonl(p, []))
            if max(idx.values()) > 0.4 * self.stats["eval_mc"]:
                self.warnings.append(f"mc answer positions unbalanced: {dict(idx)}")

        p = self.root / "eval/ultra_eval_sessions.jsonl"
        for r in load_jsonl(p, self.errors) if p.exists() else []:
            w = f"session:{r.get('id')}"
            self.check_dialog(w, r, eval_allowed, is_eval=True)
            if not r.get("probes"):
                self.err(w, "eval session needs at least one probe")
            for t in r.get("turns", []):
                eval_shingles |= shingles(t.get("content", ""))
            self.stats["eval_sessions"] += 1

        for p in sorted((self.root / "train").glob("ultra_sft_shard_*.jsonl")):
            for r in load_jsonl(p, self.errors):
                w = f"{p.stem}:{r.get('id')}"
                self.check_dialog(w, r, train_allowed, is_eval=False)
                for t in r.get("turns", []):
                    hit = shingles(t.get("content", "")) & eval_shingles
                    if hit:
                        self.err(w, f"shares 8-gram with eval: {next(iter(hit))!r}")
                        break
                self.stats["train_dialogs"] += 1
                self.stats[f"train_turns_{min(len(r.get('turns', [])) // 2, 6)}x"] += 1

        if self.stats["assistant_turns"]:
            frac = self.stats["assistant_expanded"] / self.stats["assistant_turns"]
            self.stats["expanded_pct"] = round(100 * frac)
            if frac > 0.35:
                self.warnings.append(f"{100 * frac:.0f}% of assistant turns exceed {SHORT_WORDS} words (target ~20%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--max-errors", type=int, default=60)
    ap.add_argument("--require-eval-ready", action="store_true",
                    help="Fail unless Phase A has substantial, validated held-out coverage and judge rubric")
    args = ap.parse_args()
    c = Checker(args.root)
    c.run()
    if args.require_eval_ready:
        c.eval_ready()
    print("stats:", json.dumps(dict(c.stats), sort_keys=True))
    for wmsg in c.warnings:
        print("WARN", wmsg)
    if c.errors:
        for e in c.errors[: args.max_errors]:
            print("ERROR", e)
        print(f"FAIL ({len(c.errors)} errors)")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
