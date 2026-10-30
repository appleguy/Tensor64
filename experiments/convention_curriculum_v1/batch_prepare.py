#!/usr/bin/env python3
"""Create bounded source-family prompts for an existing LOCAL runner. No inference.
Outputs a portable runlist; never dispatches, schedules, rents or loads a model.
"""
import argparse
from pathlib import Path
import json
import forge

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--role',choices=sorted(forge.ROLES),default='train')
    p.add_argument('--round',type=int,default=1)
    p.add_argument('--stage',choices=['auto','qa','questions','conversation'],default='auto')
    a=p.parse_args();forge.require(not a.out_dir.exists(),'new output directory required')
    forge.require(1<=a.round<=999,'invalid round')
    rows=forge.read_jsonl(a.sources);sources=forge.validate_sources(rows)
    a.out_dir.mkdir(parents=True);runlist=[]
    for sid,s in sorted(sources.items()):
        if s['role']!=a.role:continue
        if a.role=='train' and not s['approved_for_training']:continue
        stage=a.stage if a.stage!='auto' else ('stories' if s['kind']=='fiction' else 'qa')
        if a.role!='train':stage='questions'
        packet,instructions=forge.make_packet(rows,[sid],stage,a.count,
            'training' if a.role=='train' else 'evaluation',f'round-{a.round:03d}-{sid}')
        d=a.out_dir/packet['packet_id'];d.mkdir()
        forge.write_json(d/'packet.json',packet)
        prompt=forge.packet_prompt(packet,instructions);forge.new_write(d/'prompt.txt',prompt)
        forge.write_json(d/'messages.json',{'messages':[{'role':'user','content':prompt}]})
        runlist.append({'id':packet['packet_id'],'source_id':sid,'role':a.role,'topic':s['topic'],
            'stage':stage,'count':a.count,'prompt_path':str((d/'prompt.txt').relative_to(a.out_dir)),
            'packet_path':str((d/'packet.json').relative_to(a.out_dir)),
            'prompt_sha256':forge.text_sha(prompt),'packet_sha256':packet['packet_sha256'],
            'state':'PROMPT_PREPARED_NO_INFERENCE','fixture_only':s['fixture_only']})
    forge.new_write(a.out_dir/'runlist.jsonl',''.join(forge.canonical(x)+'\n' for x in runlist))
    print(forge.canonical({'prepared_packets':len(runlist),'requested_records':sum(x['count'] for x in runlist),'inference_executed':False,'role':a.role}))
if __name__=='__main__':
    try:main()
    except (forge.ForgeError,OSError,KeyError) as e:raise SystemExit(str(e))
