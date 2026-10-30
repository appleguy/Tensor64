#!/usr/bin/env python3
"""Build source-bound local-model prompts from small curated starter sources.
No network, inference, scheduling, token scoring or automatic data acceptance.
"""
from pathlib import Path
import argparse,json
import forge

ROOT=Path(__file__).resolve().parent

def build(out_dir):
    forge.require(not out_dir.exists(),'new starter output directory required')
    rows=forge.read_jsonl(ROOT/'starter_sources.jsonl');forge.validate_sources(rows)
    out_dir.mkdir(parents=True)
    runlist=[]
    for source in rows:
        stage='conversation' if source['topic']=='grounded_conversation' else 'stories' if source['kind']=='fiction' else 'qa'
        packet,instructions=forge.make_packet(rows,[source['source_id']],stage,8,batch_label='starter-'+source['source_id'])
        folder=out_dir/source['source_id'];folder.mkdir()
        text=forge.packet_prompt(packet,instructions)
        forge.write_json(folder/'packet.json',packet);forge.new_write(folder/'prompt.txt',text)
        forge.write_json(folder/'messages.json',{'messages':[{'role':'user','content':text}],'inference_executed':False})
        runlist.append({'packet_id':packet['packet_id'],'source_id':source['source_id'],'topic':source['topic'],
                        'count':8,'prompt':str(folder/'prompt.txt'),'packet':str(folder/'packet.json'),
                        'expected_response':str(folder/'response.json'),'state':'PREPARED_NOT_GENERATED'})
    forge.write_json(out_dir/'RUNLIST.json',{'schema':'t64-starter-runlist-v1','requests':runlist,
        'requested_drafts':sum(r['count'] for r in runlist),'models_started':0,'outputs_accepted':0,
        'training_eligible_rows':0,'meaning':'Bounded source summaries are approved authoring inputs, not a complete curriculum or generated labels. Global corpus overlap remains an unresolved downstream check.'})
    print(json.dumps({'packets':len(runlist),'requested_drafts':8*len(runlist),'models_started':0,'output':str(out_dir)}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True)
    build(p.parse_args().out_dir)
