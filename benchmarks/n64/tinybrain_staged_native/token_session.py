"""Matched LIST lifetime permissions for a previously checked selected issue plan."""
import json
from pathlib import Path
import sys
import mixed_issue_v8
import joint_precision_v8 as precision
import joint_token_v8
from token_mixed import v, hv


def compile_pair(lane, path):
    doc=json.loads(path.read_text())
    desc=v.desc.default()
    sources=(lane/'joint_actions.inc').read_text(),(lane/'attention_actions.inc').read_text()
    pin=precision.bind_plan(json.loads(path.with_name(path.stem+'_plan.json').read_text()),*sources)
    dense=joint_token_v8.load(path.with_name(path.stem+'_waves.json'),desc,pin,*sources)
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
    if width!=4:
        raise ValueError('reader requires four guarded pages')
    shared=dict(bypass='rolling',credits=width,hint=False,switch='drained')
    return dict(schema='tick-session-v1',image=doc['image'],
                control=dict(shared,lifetime='batch',ordinary='direct'),
                selected=dict(shared,lifetime='handback',ordinary='singleton'))


if __name__=='__main__':
    lane,path,out=map(Path,sys.argv[1:])
    hv.put(out,json.dumps(compile_pair(lane,path),indent=2)+'\n')

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
