#!/usr/bin/env python3
"""Post-filter a screened candidate dir (screen_existing_sft_v1.py output) with (a) the CURRENT refusal_filter rules (stricter,
monotone: rows can only be dropped) and (b) the full-detector language check on the JOINED dialogue (the independent verifier's rule,
which the speed-optimised screen skipped).  Writes a new immutable dir with the same row schema + a filter_report that records
parent report SHA, per-reason drops and the spot-check sample files.  Run with the private venv.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path

from lingua import Language, LanguageDetectorBuilder

import refusal_filter as RF
from filter_english_sft import RULE_VERSION, digest_file, filter_text, messages_from_standard
from verify_clean_sft import LANGS

_D = {}


def _init():
    _D["d"] = LanguageDetectorBuilder.from_languages(*(getattr(Language, x) for x in LANGS)).build()


def _chk(args):
    line, = args
    r = json.loads(line)
    msgs = messages_from_standard(r)
    if not msgs:
        return line, "malformed", []
    rr = RF.dialogue_reasons(msgs)
    if rr:
        return line, "refusal_filter:" + rr[0], rr
    f = filter_text("\n\n".join(m["content"] for m in msgs), _D["d"])
    if f:
        return line, "joined_dialogue_filter:" + f, []
    return line, None, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    if a.out_dir.exists():
        raise SystemExit("immutable output exists")
    parent = json.loads((a.in_dir / "filter_report.json").read_text())
    a.out_dir.mkdir(mode=0o700)
    drops = collections.Counter(); any_hits = collections.Counter(); kept = collections.Counter(); samples = collections.defaultdict(list)
    with mp.Pool(a.workers, initializer=_init) as pool:
        for split in ("train", "heldout"):
            src = a.in_dir / f"{split}_clean_sft.jsonl"
            with src.open(encoding="utf-8") as f, (a.out_dir / f"{split}_clean_sft.jsonl").open("x", encoding="utf-8") as w:
                for line, reason, rr in pool.imap(_chk, ((l,) for l in f), chunksize=64):
                    r = json.loads(line)
                    for n in rr:
                        any_hits[n] += 1
                    if reason:
                        drops[(split, reason)] += 1
                        k = reason
                        if len(samples[k]) < 40:
                            samples[k].append({"id": r["id"], "reason": reason, "all": rr,
                                               "messages": [{"role": m["role"], "content": m["content"][:500]} for m in r["messages"]]})
                        continue
                    r["refusal_rule_version"] = RF.RULE_VERSION
                    w.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
                    kept[(r["source"].split("/")[0], split)] += 1
    files = {s: {"path": s + "_clean_sft.jsonl", "bytes": (a.out_dir / (s + "_clean_sft.jsonl")).stat().st_size,
                 "sha256": digest_file(a.out_dir / (s + "_clean_sft.jsonl"))} for s in ("train", "heldout")}
    rep = dict(parent)
    rep.update({"refusal_rule_version": RF.RULE_VERSION, "parent_filter_report_sha256": digest_file(a.in_dir / "filter_report.json"),
                "refine_script_sha256": digest_file(Path(__file__)), "refusal_filter_sha256": digest_file(Path(__file__).with_name("refusal_filter.py")),
                "postfilter_drops": {f"{s}:{r}": n for (s, r), n in sorted(drops.items())},
                "postfilter_refusal_pattern_any_match": dict(any_hits.most_common()),
                "accepted_by_source_split": {f"{s}:{sp}": n for (s, sp), n in sorted(kept.items())},
                "files": files, "training_admission": "candidate_only_not_certified", "policy": RULE_VERSION})
    (a.out_dir / "filter_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    (a.out_dir / "review_postfilter_dropped_samples.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False))
    print(json.dumps({"drops": rep["postfilter_drops"], "kept": rep["accepted_by_source_split"]}, indent=1))


if __name__ == "__main__":
    main()
