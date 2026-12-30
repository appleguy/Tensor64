"""Matched LIST lifetime permissions for a previously checked selected issue plan."""
import json
from pathlib import Path
import argparse
from codesign.tick_e2e import joint_session as js
import mixed_issue_v8
import joint_precision_v8 as precision
import joint_token_v8
from token_mixed import v, hv


def validate_mixed(lane, path):
    doc=json.loads(path.read_text())
    desc=v.desc.default()
    sources=(lane/'joint_actions.inc').read_text(),(lane/'attention_actions.inc').read_text()
    pin=precision.bind_plan(json.loads(path.with_name(path.stem+'_plan.json').read_text()),*sources)
    dense=joint_token_v8.load(path.with_name(path.stem+'_waves.json'),desc,pin,*sources,memory=doc.get('memory'))
    mixed_issue_v8.load(doc,desc,dense,'selected',doc['q4s_mask'])
    widths=set()
    for layer in doc['layers']:
        live=set()
        peak=0
        for req,op,page,ram in layer['bypass']['selected']:
            if op=='SD_ISSUE':
                live.add(page)
                peak=max(peak,len(live))
            if op=='PI_JOIN_RESTORE':
                live.remove(page)
        if live:
            raise ValueError('undrained bypass template')
        widths.add(peak)
    width,=widths
    return doc,width


def compile_pair(image, width, control, selected):
    """Lower the two checked witnesses, including a selection of the control."""
    pair=dict(schema='tick-session-v1', image=image)
    for name, result in (('control',control),('selected',selected)):
        permission=js.permissions(result)
        if permission['credits']!=width:
            raise ValueError('session grant and bypass width disagree')
        # Preserve the deployed JSON field order for reproducible build inputs.
        pair[name]={k: permission[k] for k in
                    ('bypass','credits','hint','switch','lifetime','ordinary')}
    return pair


if __name__=='__main__':
    from session_v6 import execute
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('lane','path','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--timed',type=Path,default=Path('codesign/l1-20261211/cycle-12b-20261212/specialists/image-c-sd-overlap-20261226/console-cycle-20261227/search/sd-answer-20261228/answer/packed-kernels/timed'))
    parser.add_argument('--singleton-delta',type=int,default=0,help='extra modeled Count ticks per singleton')
    args=parser.parse_args()
    policy=execute(args.timed,args.lane,args.path,singleton_delta=args.singleton_delta)
    if args.out.exists():
        if json.loads(args.out.read_text())!=policy:
            raise ValueError(f'output changed {args.out}')
    else:
        hv.put(args.out,json.dumps(policy,indent=2)+'\n')

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
