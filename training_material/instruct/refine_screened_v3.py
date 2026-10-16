#!/usr/bin/env python3
"""Math/code hardening pass over a screened SFT candidate (found necessary by the 2026-10-16 teacher-rewrite spot check: topology / set-theory
questions passed the regex-only SFT math gate).  Drops any dialogue whose joined text trips the pretraining policy screen
(`experiments/t64_quality/policy_screen_pretrain_v1.py`: math lexicon/latex/arithmetic, code/markup, non-English, low-English) or contains >=2 hits of
an extra pure-math vocabulary.  Monotone (rows only dropped); writes a new immutable dir + report with per-reason counts."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "t64_quality"))
sys.path.insert(0, str(HERE))
import policy_screen_pretrain_v1 as P  # noqa: E402
from filter_english_sft import digest_file  # noqa: E402
import refusal_filter as RF  # noqa: E402

EXTRA = re.compile(r"(?i)\b(topolog\w*|compactness|compact set|manifold|homomorph\w*|isomorph\w*|eigen\w*|vector space|matrix|matrices|theorem|lemma|corollary|"
                   r"polynomial|derivative|integral|differential equation|logarithm\w*|trigonometr\w*|permutation|combinatori\w*|cardinality|subset|"
                   r"prime number|algebra\w*|calculus|geometr\w*|equation\w*|hypotenuse|axiom|deductively valid|syllogism|modus ponens|proof by)\b")


def reasons(messages):
    t = "\n".join(m["content"] for m in messages)
    r = ["policy_screen:" + x for x in P.reasons(P.features(t))]
    if len(EXTRA.findall(t)) >= 2:
        r.append("extra_math_vocabulary>=2")
    r += ["refusal_filter_current:" + x for x in RF.dialogue_reasons(messages)]  # patterns added after the v2 screen (e.g. 'Assume the personality of')
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists():
        raise SystemExit("immutable output exists")
    parent = json.loads((a.in_dir / "filter_report.json").read_text())
    a.out_dir.mkdir(mode=0o700)
    drops, first, kept = collections.Counter(), collections.Counter(), collections.Counter()
    samples = collections.defaultdict(list)
    for split in ("train", "heldout"):
        with (a.in_dir / f"{split}_clean_sft.jsonl").open(encoding="utf-8") as f, (a.out_dir / f"{split}_clean_sft.jsonl").open("x", encoding="utf-8") as w:
            for line in f:
                r = json.loads(line)
                rs = reasons(r["messages"])
                if rs:
                    first[(split, rs[0])] += 1
                    for x in rs:
                        drops[x] += 1
                    if len(samples[rs[0]]) < 25:
                        samples[rs[0]].append({"id": r["id"], "reasons": rs, "first_user": r["messages"][0]["content"][:300]})
                    continue
                w.write(line)
                kept[(r["source"].split("/")[0], split)] += 1
    rep = dict(parent)
    rep.update({"parent_filter_report_sha256": digest_file(a.in_dir / "filter_report.json"),
                "math_hardening_script_sha256": digest_file(Path(__file__)), "policy_screen_sha256": digest_file(Path(P.__file__)),
                "math_hardening_first_reason_drops": {f"{s}:{r}": n for (s, r), n in sorted(first.items())},
                "math_hardening_any_match_counts": dict(drops.most_common()),
                "accepted_by_source_split": {f"{s}:{sp}": n for (s, sp), n in sorted(kept.items())},
                "files": {s: {"path": s + "_clean_sft.jsonl", "bytes": (a.out_dir / (s + "_clean_sft.jsonl")).stat().st_size,
                              "sha256": digest_file(a.out_dir / (s + "_clean_sft.jsonl"))} for s in ("train", "heldout")},
                "training_admission": "candidate_only_not_certified"})
    (a.out_dir / "filter_report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
    (a.out_dir / "review_math_hardening_dropped.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False))
    print(json.dumps({"first_reason": rep["math_hardening_first_reason_drops"], "kept": rep["accepted_by_source_split"]}, indent=1))


if __name__ == "__main__":
    main()
