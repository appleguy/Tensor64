#!/usr/bin/env python3
"""Freeze exact research runner/source bytes into a create-only manifest."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
quality = "experiments/t64_quality/"
lab = "experiments/teacher_transfer_v1/tokenizer_lab_v1/"
study = "missions/headrank-english-tokenizer-20261103/study-v2/qualification/"
arch = "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json"
paths = [quality + n for n in (
    "model.py", "t64cs_hybrid.py", "moe_lookahead.py", "engram_v2.py", "export_tile_bits_v1.py")]
paths += [lab + n for n in (
    "gpu_projection.py", "gpu2_mellum_ce_canary.py", "sco396_matched_real_byte_kd_v1.py")]
paths += [study + n for n in ("rank_pair_core.py", "rank_pair_v1.py", "test_rank_pair_v1.py")]
paths += [study + n for n in ("rank_pair_v2.py", "lifecycle_v2.py", "post_exit_release_v2.py", "test_lifecycle_v2.py", "run_rank_pair_v2.ps1")]
paths += [arch]
doc = {"schema": "sco513-rank-source-pins-v1",
       "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
       "base_git_commit": subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip(),
       "actual_bytes_authoritative_in_shared_dirty_tree": True,
       "architecture_path": arch,
       "files": {path: hashlib.sha256((a.repo / path).read_bytes()).hexdigest() for path in paths},
       "scope": "HOST readiness only; full source snapshots retained in private run",
       "no_gpu_or_lease_action": True}
with a.out.open("x", encoding="utf-8") as f:
    json.dump(doc, f, indent=2, sort_keys=True)
    f.write("\n")
print(json.dumps({"source_manifest": str(a.out), "files": len(paths),
                  "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest()}))
