"""Fail-closed G2-B DEV-only checkpoint ranking, per evaluation/selection.md.

Inputs are already-scored BPBs, not model checkpoints. This command does not
score EVAL or generate DEV metrics. The fixed-1280 allowlist is NOT silently
rescaled for chat-scaled SFT; an absent checkpoint is a hold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

DEV_SHA = 'd4110072779f5d012dc03a423f6931706f8a508fcd1f1ea36a079590f98a113c'
SELECTION_SHA = 'fa2e3f3111c52d5cc650cfb71fb61bdb4b60b8f954919c696efdfa311b99e3a7'
ALLOWED = (320, 640, 960, 1280)
WEIGHTS = {'retro_hardware': 35/95, 'science_nature': 25/95, 'english_narrative': 20/95,
           'grounded_conversation': 15/95}
TOPICS = {'retro_games_hardware': 'retro_hardware',
          'science_nature_stable_knowledge': 'science_nature',
          'english_language_narratives': 'english_narrative',
          'grounded_conversation': 'grounded_conversation'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def dev_coverage(path):
    counts = {k: 0 for k in WEIGHTS}
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row.get('role') != 'dev' or row.get('split') != 'DEV':
                raise ValueError('not exclusively DEV')
            topic = TOPICS.get(row.get('topic_class'))
            if topic is None or type(row.get('byte_len')) is not int or row['byte_len'] <= 0:
                raise ValueError('unknown topic or invalid original bytes')
            counts[topic] += row['byte_len']
    if any(n == 0 for n in counts.values()):
        raise ValueError('DEV composite unavailable: no admitted DEV bytes for ' +
                         ', '.join(k for k,v in counts.items() if not v))
    return counts


def rank(data, coverage, allowed=ALLOWED):
    if (data.get('schema') != 'g2b-dev-bpb-v1' or data.get('role') != 'DEV'
            or data.get('dev_manifest_sha256') != DEV_SHA or type(data.get('seed')) is not int
            or not isinstance(data.get('arm'), str) or not data['arm']):
        raise ValueError('invalid DEV identity')
    if set(coverage) != set(WEIGHTS) or any(type(v) is not int or v <= 0 for v in coverage.values()):
        raise ValueError('missing DEV topic bytes')
    def checked(row):
        if not isinstance(row, dict) or not isinstance(row.get('checkpoint_sha256'), str) or len(row['checkpoint_sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['checkpoint_sha256']):
            raise ValueError('invalid checkpoint identity')
        bpbs = row.get('bpb')
        if not isinstance(bpbs, dict) or set(bpbs) != set(WEIGHTS) | {'global'}:
            raise ValueError('missing BPB component')
        if any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in bpbs.values()):
            raise ValueError('invalid BPB')
        expected = sum(bpbs[k]*coverage[k] for k in WEIGHTS)/sum(coverage.values())
        if not math.isclose(bpbs['global'], expected, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError('global BPB inconsistent with topic byte totals')
        return bpbs
    baseline = checked(data.get('pre_sft'))
    candidates = data.get('candidates')
    if not isinstance(candidates, list) or len(candidates) != len(allowed):
        raise ValueError('hold: all four prespecified checkpoints required' if len(allowed) == 4 else 'hold: all branch checkpoints required')
    if any(not isinstance(x,dict) or type(x.get('sft_update')) is not int for x in candidates) or {x['sft_update'] for x in candidates} != set(allowed):
        raise ValueError('hold: checkpoint allowlist mismatch')
    out=[]
    for x in candidates:
        b=checked(x)
        g=b['global']/baseline['global']
        d=sum(w*b[k]/baseline[k] for k,w in WEIGHTS.items())
        out.append(dict(sft_update=x['sft_update'], checkpoint_sha256=x['checkpoint_sha256'],
                        global_bpb=b['global'], bpb=b, global_ratio=g, domain_ratio=d, composite=.5*(g+d)))
    out.sort(key=lambda x:(x['composite'],x['global_bpb'],x['sft_update']))
    return {'schema':'g2b-dev-selection-v1', 'seed':data['seed'], 'arm':data['arm'],
            'dev_manifest_sha256':DEV_SHA, 'selection_sha256':SELECTION_SHA, 'persona_rule':'zero weight; remaining weights renormalized by 0.95 (Lead continuation 19)',
            'pre_sft_checkpoint_sha256':data['pre_sft']['checkpoint_sha256'], 'pre_sft_bpb':baseline,
            'topic_original_bytes':coverage, 'selected':out[0], 'ranked':out}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metrics',type=Path,required=True);ap.add_argument('--dev-manifest',type=Path,required=True)
    ap.add_argument('--selection',type=Path,default=Path('experiments/g2b_evaluation_v1/selection.md'))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--branch',type=Path,required=True); ap.add_argument('--branch-sha',required=True)
    a=ap.parse_args()
    if digest(a.dev_manifest)!=DEV_SHA or digest(a.selection)!=SELECTION_SHA: raise ValueError('DEV or selection binding mismatch')
    if digest(a.branch) != a.branch_sha: raise ValueError('branch SHA mismatch')
    branch=json.loads(a.branch.read_text()); scaled=branch['scaled_sft']
    from experiments.g2b_sft_design.chat_scaled_plan import checkpoint_selection
    selection=checkpoint_selection(scaled['plan']['updates'])
    if scaled.get('checkpoint_selection') != selection: raise ValueError('invalid branch checkpoint binding')
    metrics=json.loads(a.metrics.read_text())
    if metrics.get('seed') != scaled['seed']: raise ValueError('branch seed mismatch')
    if selection['kind'] == 'final_main':
        final=metrics.get('final_main', {})
        h=final.get('checkpoint_sha256') if isinstance(final,dict) else None
        if (metrics.get('role') != 'DEV' or metrics.get('dev_manifest_sha256') != DEV_SHA
                or not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h)):
            raise ValueError('invalid final-main identity')
        result={'schema':'g2b-dev-selection-v1','seed':scaled['seed'],'selected':{'kind':'final_main','checkpoint_sha256':h},'ranked':[]}
    else:
        result=rank(metrics,dev_coverage(a.dev_manifest),selection['sft_updates'])
    result['branch_sha256']=a.branch_sha
    result['metrics_sha256']=digest(a.metrics)
    with a.output.open('x') as f: json.dump(result,f,indent=2);f.write('\n')

if __name__ == '__main__': main()
