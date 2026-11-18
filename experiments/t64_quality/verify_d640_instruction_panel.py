"""Recheck both complete fixed95 host runs, including equal-state sampler branching."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOT, USER, load_tokenizer, text_ids
from experiments.t64_quality.replay_d640_instruction_panel import (
    CHECKPOINT_SHA, CORE, EXPORT_SHA, FIXED_SHA, GATE, GATE_SHA, OLD_ANSWERS_SHA, ROOT,
    TOKENIZER_SHA, file_sha, jsonl, pinned,
    stop_for, validate_trace,
)

FRAME = 8192*4
MODES = ('t75','greedy')
EOS_AUDIT = ROOT/'experiments/g2b_sft_design/retro_run/d640/advanced-training/validation/dedicated_eos_panel.json'
EOS_AUDIT_SHA = 'b7c355db63029eaa22b7687aa4b4f06dad18fb4c6352d401b63611a0435e15b3'


def common_state(a, b):
    n = 0
    for la, lb in zip(a[0].splitlines(), b[0].splitlines()):
        sa, sb = la.split(), lb.split()
        sl = slice(n*FRAME,(n+1)*FRAME)
        if sa[:2] != sb[:2] or sa[3:] != sb[3:] or a[1][sl] != b[1][sl]:
            raise ValueError('native decoder state diverged before the sampler branches')
        n += 1
        if sa[2] != sb[2]:
            break
    return n


def verify(root, archived, tokenizer):
    for p,h in [(archived,OLD_ANSWERS_SHA),(tokenizer,TOKENIZER_SHA),
                (GATE,GATE_SHA),(EOS_AUDIT,EOS_AUDIT_SHA)]:
        pinned(p,h)
    audit = json.loads(EOS_AUDIT.read_text())
    eos = set(audit['arms']['base']['dedicated_non_eos_ids'])
    gate = {r['id'] for r in jsonl(GATE)}
    if len(eos)!=15 or len(gate)!=20 or eos & gate:
        raise ValueError('EOS and gate IDs are not the pinned disjoint subsets')
    src = root/'receipt.json'
    receipt = json.loads(src.read_text())
    for key,want in [('schema','tensor64.d640-int4-host-panel.v1'),
                     ('checkpoint_sha256',CHECKPOINT_SHA),('export_sha256',EXPORT_SHA),
                     ('tokenizer_sha256',TOKENIZER_SHA),('archived_answers_sha256',OLD_ANSWERS_SHA),
                     ('fixed95_sha256',FIXED_SHA),('gate_sha256',GATE_SHA)]:
        if receipt.get(key) != want:
            raise ValueError(f'wrong recorded {key}')
    pinned(root/'replay',receipt['native_sha256'])
    pinned(root/'source'/CORE/'host_engram_replay.c',receipt['configured_host_sha256'])
    old = jsonl(archived)
    rows = receipt['rows']
    if len(old)!=95 or len(rows)!=2*len(old) or not eos <= {r['id'] for r in old}:
        raise ValueError('missing fixed95 or EOS subset rows')
    tok = load_tokenizer(tokenizer)
    readouts = []
    for i,r in enumerate(old):
        prompt = [BOS,USER,*text_ids(tok,r['question']),EOT,ASSISTANT]
        states, modes = [], {}
        for m,mode in enumerate(MODES):
            row = rows[2*i+m]
            if (row['index'],row['id'],row['mode'],row['cap'],row['set'])!=(i,r['id'],mode,r['cap'],r['set']):
                raise ValueError('incorrect audit row binding')
            d = root/f'{i:03d}-{mode}'
            wire, tr, q6 = d/'prompt.bin', d/'trace.txt', d/'logits.q6'
            for p,key in [(wire,'prompt_sha256'),(tr,'trace_sha256'),(q6,'q6_sha256')]:
                pinned(p,row[key])
            if wire.read_bytes()!=struct.pack(f'>8sIII{len(prompt)}H',b'T64PRM02',len(prompt),r['cap'],m,*prompt):
                raise ValueError('incorrect archived prompt wire')
            trace = tr.read_text()
            ids = validate_trace(trace,q6,prompt,r['cap'],m)
            stop = stop_for(ids)
            text = tok.decode(ids,skip_special_tokens=True).strip()
            same = (stop,len(ids),text)==(r['stop'],r['n_tokens'],r['answer'])
            if (stop,len(ids),same,r['stop'])!=(row['stop'],row['n_tokens'],row['archive_observables_equal'],
                                                row['archived_stop']):
                raise ValueError('incorrect archived comparison')
            states.append((trace,q6.read_bytes()))
            modes[mode]=ids
        checked = common_state(*states)
        readouts.append(dict(id=r['id'],archived=r['stop'],t75=stop_for(modes['t75']),
                             greedy=stop_for(modes['greedy']),common_state_rows=checked,
                             native_ids_equal=modes['t75']==modes['greedy']))
    groups = {'fixed95':readouts,'coherence20':[r for r in readouts if r['id'] in gate],
              'dedicated_eos15':[r for r in readouts if r['id'] in eos]}
    summary = {name:{arm:dict(Counter(r[arm] for r in group)) for arm in ('archived',*MODES)}
               for name,group in groups.items()}
    receipt['verification'] = dict(source_run_receipt_sha256=file_sha(src),
        dedicated_eos_audit_sha256=EOS_AUDIT_SHA, panels=summary,
        common_state_rows=sum(r['common_state_rows'] for r in readouts),
        native_modes_identical_id_sequences=sum(r['native_ids_equal'] for r in readouts),
        q6_values_rank_checked=sum(r['n_tokens'] for r in rows)*8192,
        archived_to_native_t75=dict(Counter(f"{r['archived']}->{r['t75']}" for r in readouts)))
    return receipt


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','archived','tokenizer'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.run,a.archived,a.tokenizer),sort_keys=True,indent=2))
