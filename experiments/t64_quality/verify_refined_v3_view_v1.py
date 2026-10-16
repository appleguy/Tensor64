#!/usr/bin/env python3
"""CPU verification of the refined_v3 sampler view through the SAME code path train_t64cs.py uses
(locked-eval exclusions + SHA-pinned policy list, mix general=1.0, reasoning family absent).
Independently recomputes the expected remaining eligible starts from the raw doc_spans and compares; draws a real masked batch.
Usage: verify_refined_v3_view_v1.py --corpus E:\\...\\english_facts_refined_v2 --evals T:\\...\\evals --policy LIST.json --policy-sha HEX --out receipt.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--evals", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--policy-sha", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler, merge_policy_exclusions, sha
    from experiments.t64_quality.train_t64cs import load_locked_eval_exclusions
    ex, man = load_locked_eval_exclusions(a.evals, "refined")
    if sha(a.corpus / "build_manifest.json") != man:
        raise SystemExit("corpus manifest differs from the pinned refined_v2")
    merged = merge_policy_exclusions(ex, a.policy, a.policy_sha, man)
    res = {}
    for split in ("train", "val"):
        sampler, stats = build_eval_disjoint_sampler(a.corpus, split, 256, {"general": 1.0}, 0, 8192, 1996, merged)
        banned = merged[split]["general"]
        exp_total = exp_removed = 0
        with (a.corpus / f"{split}_general.doc_spans.jsonl").open() as f:
            for l in f:
                d = json.loads(l)
                n = int(d["end"]) - int(d["start"]) - 1
                exp_total += n
                if d["sha256"] in banned:
                    exp_removed += n
        remaining = stats["general"]["remaining_eligible_starts"]
        ok = remaining == exp_total - exp_removed and stats["general"]["documents_excluded"] == len(banned)
        x, y, left, n = sampler.batch(16, torch.device("cpu"))
        res[split] = {"stats": stats["general"], "expected_remaining_starts": exp_total - exp_removed, "match": ok,
                      "banned_docs": len(banned), "batch_shape": list(x.shape), "supervised_targets": int(n),
                      "families_in_sampler": list(sampler.names)}
        if not ok or list(sampler.names) != ["general"]:
            raise SystemExit("VIEW MISMATCH " + json.dumps(res))
    rec = {"schema": "t64-refined-v3-view-verification-v1", "policy_exclusion_sha256": a.policy_sha, "corpus_manifest_sha256": man,
           "result": res, "locked_eval_docs_included_in_banned": True, "created_utc": datetime.now(timezone.utc).isoformat()}
    a.out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
