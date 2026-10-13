#!/usr/bin/env python3
"""Independent CPU smoke and SHA receipt for no-copy 48-prompt-safe data views."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))

from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import (
    pinned_exclusion_groups, build_eval_disjoint_sampler, sha,
)


def run(args):
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise FileExistsError("Receipt is create-only")
    if sha(args.corpus/"build_manifest.json") != args.corpus_sha256:
        raise ValueError("Untrusted compiled corpus manifest")
    groups = pinned_exclusion_groups(args.audit,args.audit_sha256,args.corpus_sha256)
    if sum(len(groups[split][fam]) for split in ("train","val") for fam in ("general","reasoning")) != 9:
        raise RuntimeError("Expected exactly nine excluded documents")
    if any(groups["val"][fam] for fam in ("general",)) or len(groups["val"]["reasoning"]) != 1:
        raise RuntimeError("Unexpected val exclusion distribution")
    import torch
    probes={}
    for split in ("train","val"):
        mix={"general":0.92,"reasoning":0.08}
        sampler, stats = build_eval_disjoint_sampler(
            args.corpus,split,128,mix,
            eos_token_id=0,vocab_size=8192,seed=1996,exclusions=groups)
        x,y,left,n = sampler.batch(8,torch.device("cpu"))
        if x.shape != (8,128) or y.shape != (8,128) or n<=0 or not (y!=-100).any():
            raise RuntimeError("Masked sampler did not emit valid next-token training batch")
        # The exclusion filter operates at complete document ranges. No eligible
        # sampling range may equal the excluded source range.
        probes[split] = {
            "families":stats,
            "supervised_target_count":n,
            "ignored_target_positions":int((y==-100).sum()),
            "batch_shape":list(x.shape),
        }
    result={
        "schema":"t64-english-facts-SHA-pinned-virtual-clean-view-v1",
        "data_manifest_sha256":args.corpus_sha256,
        "compiled_audit_sha256":args.audit_sha256,
        "exclusions":{split:{fam:sorted(groups[split][fam]) for fam in ("general","reasoning")}
                      for split in ("train","val")},
        "probes":probes,
        "source_binary_modified":False,
        "physical_data_rewritten":False,
        "semantically_disjoint_certified":False,
        "created_utc":datetime.now(timezone.utc).isoformat(),
    }
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="exclusions"},indent=2))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus",type=Path,required=True)
    ap.add_argument("--corpus-sha256",required=True)
    ap.add_argument("--audit",type=Path,required=True)
    ap.add_argument("--audit-sha256",required=True)
    ap.add_argument("--output",type=Path,required=True)
    run(ap.parse_args())


if __name__=="__main__":main()
