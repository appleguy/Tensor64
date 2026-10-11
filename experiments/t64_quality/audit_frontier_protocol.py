#!/usr/bin/env python3
"""Fail-closed static audit of proposed architecture pilots and sampler assumptions."""
import argparse
import json
from pathlib import Path
from experiments.t64_quality.prepare_frontier_jobs import build_jobs

# Architecture overrides that do not alter sampling shape or source mixture.
SAMPLER_INDEPENDENT_KEYS={'n_kv_heads','kv_share_loops','top_k','route_mode','loops'}

def audit(jobs):
    if not jobs:raise ValueError('no jobs')
    shared=('steps','batch_size','seq_len','seed','tokens')
    for key in shared:
        if len({j[key] for j in jobs})!=1:raise ValueError(f'mismatched {key}')
    for job in jobs:
        if set(job['arch'])-SAMPLER_INDEPENDENT_KEYS:
            raise ValueError(f'architecture alters unverified sampler dimensions: {job["name"]}')
        if job['tokens']!=job['steps']*job['batch_size']*job['seq_len']:
            raise ValueError('incorrect token accounting')
    return {'status':'STATIC_PROTOCOL_AUDIT_ONLY','matched_training_dimensions':{k:jobs[0][k] for k in shared},'candidate_count':len(jobs),'sampler_assumption':'MixtureSampler uses independent NumPy default_rng(seed); model init uses torch.manual_seed(seed); identical source memmaps, persona corpus and trainer version are REQUIRED but not verified here','blocking_checks_before_launch':['Hash every train/validation .bin and tokenizer artifact on each host','Hash persona train corpus; do not rely on seed if generation differs','Confirm model forward consumes no sampler RNG','Freeze trainer git commit and CUDA/torch versions','Freeze evaluation IDs and scoring implementation','Verify resume restores sampler and optimizer state','Do not overlap active training or modify existing queues']}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(build_jobs());a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
