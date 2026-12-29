"""TBRS Broad64 host replay. Count actual sigmoid and CPU paths through stop."""
import argparse
import json
from subprocess import PIPE
from pathlib import Path

import broad_projection as bp
from resident_frequency_build import frequency
from resident_sigmoid_build import sigmoid

FLAGS = ('-O3','-DTB_PK_ENABLE_STRIP')
WORK = '/mnt/d/t64/broad-sigmoid-host-20261228'


def counters(src):
    end = '    return 0;\n}\n'
    assert src.endswith(end)
    return src[:-len(end)] + r"""
    assert((tbrs_rsp+tbrs_cpu)*12==measured.down_jobs);
    printf("@%u %u\n",tbrs_rsp,tbrs_cpu);
""" + end


def read(raw, prompts):
    results, counts = {}, {}
    for line in raw.read_text().splitlines():
        key, ids, ((packed, cpu),) = json.loads(line)
        p = len(prompts[key])
        if key in results or packed+cpu != 4*(11*p+1+12*(len(ids)-1)):
            raise ValueError(key)
        if (not 0<len(ids)<=128-p or any(not 0<=i<32000 for i in ids)
                or set(ids[:-1]) & {1,7} or (len(ids)<128-p and ids[-1] not in {1,7})):
            raise ValueError(key)
        results[key], counts[key] = ids, [packed,cpu]
    return results, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--check-reference',action='store_true',
                        help='Check the saved TBMA trajectories with TBRF and TBRS compiler flags')
    args = parser.parse_args()
    prompts,_ = bp.dec.controls(args.control)
    ref = bp.read(args.reference/'predictions.jsonl',prompts)
    assert ref.keys()==prompts.keys()
    args.output.mkdir(exist_ok=True)
    if args.check_reference:
        text = bp.evaluate(prompts,PIPE,adapt=frequency,extra_flags=FLAGS,
                           work_root='/mnt/d/t64/tbrf-matched-host-20261228')
        control = dict(map(json.loads,text.splitlines()))
        assert control.keys()==ref.keys()
        diff = {k:v for k,v in control.items() if v!=ref[k]}
        (args.output/'tbrf-check.json').write_text(json.dumps(dict(compared=len(control),differences=diff))+'\n')
        if diff:
            raise ValueError('TBRF differs from archived trajectories')
    raw = args.output/'sigmoid.jsonl'
    prior = read(raw,prompts)[0] if raw.exists() else {}
    todo = {k:prompts[k] for k in sorted(prompts,key=lambda k:k!='b18') if k not in prior}
    if todo:
        with raw.open('a') as out:
            bp.evaluate(todo,out,trace_hook=counters,adapt=sigmoid,
                        extra_flags=FLAGS,work_root=WORK)
    results,counts = read(raw,prompts)
    assert results.keys()==ref.keys()
    changed = [k for k in results if results[k]!=ref[k]]
    summary = dict(total=len(results),changed=changed,generated=sum(map(len,results.values())),
                   packed=sum(x for x,y in counts.values()),fallback=sum(y for x,y in counts.values()),
                   caps=[k for k,v in results.items() if v[-1] not in (1,7)])
    print(summary)
    if not summary['packed']:
        raise ValueError('No packed sigmoid calls')
    if changed:
        parts = bp.dec.vocabulary({i for ids in results.values() for i in ids})
        text = bp.dec.render(prompts,{k:[v] for k,v in results.items()},4,parts)
        (args.output/'sigmoid.tsv').write_text(text)
    (args.output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()

# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
