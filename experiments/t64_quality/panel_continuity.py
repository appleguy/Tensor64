#!/usr/bin/env python3
"""Cheap continuity counts for a sample_checkpoint_panel.py JSONL (story rows), so drift is counted, not eyeballed.

Per story:
  new_names     distinct capitalised names in the continuation that are not in the opening. A name is a
                capitalised word that is not a sentence's first word, not quoted-speech-initial, and not in
                COMMON.
  name_switch   1 if the opening names a character and the continuation introduces another name.
  pronoun_mix   1 if the continuation uses both he/him/his and she/her, more than once each.
  rep4          share of repeated word 4-grams in the continuation.
These are heuristics (no parser). Read them with the text; they show trends across checkpoints, not truth.

usage: panel_continuity.py PANEL.jsonl [PANEL2.jsonl ...]
"""
import json
import re
import sys

COMMON = set("""I The A An And But Then When One As It He She They We You His Her Their Our My Your This That
There These Those In On At By For With From To Of Once Suddenly Together Every Each After Before While
Inspired Instead With What Who Why How Where Yes No Oh Hello Hi Mom Dad Mommy Daddy Grandma Grandpa
Mr Mrs Ms Miss Dr Sir King Queen Prince Princess God Today Tomorrow Monday Tuesday Wednesday Thursday
Friday Saturday Sunday January February March April May June July August September October November
December English""".split())
MALE = re.compile(r"\b(he|him|his|himself)\b", re.I)
FEMALE = re.compile(r"\b(she|her|hers|herself)\b", re.I)


def names(text):
    out = set()
    for sent in re.split(r'(?<=[.!?])\s+|\n+|"\s*', text):
        words = re.findall(r"[A-Za-z']+", sent)
        for w in words[1:]:
            if w[0].isupper() and w not in COMMON and len(w) > 1:
                out.add(w)
    return out


def score(row):
    opening, text = row["prompt"], row["text"]
    first = set(re.findall(r"\b[A-Z][a-z]+\b", opening)) - COMMON
    new = names(text) - first - names(opening)
    m, f = len(MALE.findall(text)), len(FEMALE.findall(text))
    w = text.lower().split()
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    rep = 1 - len(set(grams)) / len(grams) if grams else 0.0
    return {"new_names": sorted(new), "name_switch": int(bool(first) and bool(new)),
            "pronoun_mix": int(m > 1 and f > 1), "rep4": round(rep, 3)}


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        stories = [r for r in rows if r["kind"] == "story"]
        s = [score(r) for r in stories]
        n = len(s)
        ended = sum(r["stop"] == "eos" for r in stories)
        print(json.dumps({
            "panel": path, "stories": n, "ended_eos": ended,
            "name_switch": sum(x["name_switch"] for x in s),
            "with_new_names": sum(bool(x["new_names"]) for x in s),
            "pronoun_mix": sum(x["pronoun_mix"] for x in s),
            "mean_rep4": round(sum(x["rep4"] for x in s) / max(n, 1), 3),
            "mean_tokens": round(sum(r["new_tokens"] for r in stories) / max(n, 1), 1),
        }))
        for r, x in zip(stories, s):
            if x["new_names"] or x["pronoun_mix"]:
                print("  -", r["prompt"][:50], "| new:", ",".join(x["new_names"]), "| mix" if x["pronoun_mix"] else "")


if __name__ == "__main__":
    main()
