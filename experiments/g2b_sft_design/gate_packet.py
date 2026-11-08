"""Gate result handling shared by the host trajectory runner.

The caller supplies completed trajectories from the C decoder. No model,
checkpoint, sampler, or synthetic trajectory is selected here.
"""
from __future__ import annotations
import json
import secrets
from pathlib import Path
from experiments.g2b_evaluation_v1.score_g2b import repeated_windows


def prepare(rows, decode, eos_id):
    """Prepare private scores and a blind packet from completed trajectories.

    decode returns (token IDs, decoded answer, stop reason), with EOS included
    as the final token only when the model actually emits it.
    """
    if type(eos_id) is not int or eos_id < 0: raise ValueError('invalid tokenizer EOS')
    packet=[]; private=[]; seen=set()
    for row in rows:
        pid=row['id']; question=row['question']; cap=row['answer_cap_tokens']
        if not isinstance(pid,str) or pid in seen or not isinstance(question,str) or type(cap) is not int or cap <= 0:
            raise ValueError('invalid prompt identity or cap')
        seen.add(pid)
        primary=decode(row,'primary'); greedy=decode(row,'greedy')
        checked=[]
        for result in (primary,greedy):
            ids, answer, stop = result
            if (not isinstance(ids,list) or len(ids)>cap or any(type(t) is not int or t<0 for t in ids)
                    or not isinstance(answer,str) or stop not in ('eos','cap')
                    or (stop=='eos') != (bool(ids) and ids[-1] == eos_id)
                    or eos_id in ids[:-1] or (stop=='cap' and len(ids)!=cap)):
                raise ValueError('invalid trajectory termination')
            checked.append({'ids':ids,'answer':answer,'stop':stop,'eos':stop=='eos'})
        blind=secrets.token_hex(16)
        packet.append({'blind_id':blind,'question':question,'answer':checked[0]['answer']})
        total,repeated,share,severe=repeated_windows(checked[1]['answer'])
        private.append({'blind_id':blind,'prompt_id':pid,'primary':checked[0],'greedy':checked[1],
                        'greedy_4gram_windows':total,'greedy_repeated_windows':repeated,
                        'greedy_repetition_fraction':share,'greedy_severe_repetition':severe})
    return packet,private


def write_new(path, data):
    """Exclusive files prevent an accidental overwrite of a frozen reader packet."""
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')
