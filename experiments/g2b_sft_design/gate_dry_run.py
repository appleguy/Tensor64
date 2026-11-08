"""T75/greedy dry run using the staged, checkpoint-derived G3 host."""
from __future__ import annotations
import argparse, hashlib, json, os, struct, subprocess
from pathlib import Path
from experiments.g2b_sft_design import gate_host_stage, gate_packet, templates
from experiments.g2b_sft_design.export_checkpoint_intermediate import sha, TOKENIZER


def check_selection(path, expected_sha, checkpoint_sha):
    if sha(path)!=expected_sha: raise ValueError('selection hash mismatch')
    choice=json.loads(Path(path).read_text())
    if choice.get('schema')!='g2b-dev-selection-v1' or choice.get('selected',{}).get('checkpoint_sha256')!=checkpoint_sha:
        raise ValueError('checkpoint is not the DEV-selected checkpoint')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('export','checkpoint','architecture','tokenizer','out'): ap.add_argument('--'+n, type=Path, required=True)
    ap.add_argument('--selection',type=Path); ap.add_argument('--selection-sha')
    a=ap.parse_args(); export=a.export.resolve(); checkpoint=a.checkpoint.resolve(); arch=a.architecture.resolve(); tokpath=a.tokenizer.resolve(); out=a.out.resolve()
    if sha(tokpath)!=TOKENIZER or json.loads((export/'manifest.json').read_text())['tokenizer_sha256']!=TOKENIZER: raise ValueError('tokenizer pin mismatch')
    if bool(a.selection) != bool(a.selection_sha): raise ValueError('selection and SHA required together')
    if a.selection:
        check_selection(a.selection,a.selection_sha,sha(checkpoint))
    tok=templates.load_tokenizer(tokpath); eos=tok.token_to_id('<|t64_eos|>')
    bindings=json.loads(Path('experiments/g2b_sft_design/gate_input_bindings.json').read_text())
    sets={}
    for name in ('gate_panel.jsonl','should_terminate_eos.jsonl'):
        path=Path('experiments/g2b_evaluation_v1')/name
        if sha(path)!=bindings['files'][name]['sha256']: raise ValueError('panel pin mismatch')
        sets[name]=[json.loads(s) for s in path.read_text().splitlines() if s]
        if name == 'should_terminate_eos.jsonl':
            for row in sets[name]: row.setdefault('answer_cap_tokens', 96 if row.get('story') else 64)
    out.mkdir(parents=True,exist_ok=False); exe=gate_host_stage.stage(export,checkpoint,arch,out/'staged')
    args=[str(exe),str(out/'staged/weights_full.bin'),str(out/'prompt.bin'),str(export/'engram_kv_fused.bin'),str(export/'engram_norms.bin'),str(export/'sol11_bank.bin'),str(out/'staged/moe_experts.bin')]
    def decode(row,mode):
        ids=[templates.BOS,templates.USER,*templates.text_ids(tok,row['question']),templates.EOT,templates.ASSISTANT]
        cap=row['answer_cap_tokens']
        if len(ids)>128 or len(ids)+cap>257: raise ValueError('prompt plus cap exceeds staged context')
        (out/'prompt.bin').write_bytes(b'T64PRM01'+struct.pack('>III',1,1,128)+struct.pack('>128H',*(ids+[0]*(128-len(ids)))))
        env=dict(os.environ,T64_G3_ASSETS=str(export),G2B_PROMPT_LEN=str(len(ids)),G2B_CAP=str(cap),G2B_EOS=str(eos),G2B_SAMPLER='t75' if mode=='primary' else 'greedy')
        run=subprocess.run(args,env=env,check=True,capture_output=True,text=True)
        answer=[int(line) for line in run.stdout.splitlines()]
        if not answer or any(i<0 or i>=16384 for i in answer): raise ValueError('invalid host token stream')
        stop='eos' if answer[-1]==eos else 'cap'
        return answer,tok.decode(answer,skip_special_tokens=True),stop
    packet, private=gate_packet.prepare(sets['gate_panel.jsonl'],decode,eos)
    gate_packet.write_new(out/'blind.json',packet);gate_packet.write_new(out/'gate_private.json',private)
    _, eos_private=gate_packet.prepare(sets['should_terminate_eos.jsonl'],decode,eos)
    gate_packet.write_new(out/'eos_private.json',eos_private)
    gate_packet.write_new(out/'metadata.json',{'mode':('DEV-SELECTED T75 PRIMARY, GREEDY SECONDARY' if a.selection else 'SYNTHETIC CHECKPOINT DRY RUN; T75 PRIMARY, GREEDY SECONDARY; NOT GATE SCORING'),'selection_sha256':a.selection_sha,'checkpoint_sha256':sha(checkpoint),'export_manifest_sha256':sha(export/'manifest.json'),'t75_sampler_c_sha256':'82141bdeefa9f88c9f1786b9804eddca0fd2a3ee83a4685608e5e1a3432fd35f','t75_sampler_h_sha256':'e74ab8d79972838602749f0a810aea5c3130b7c76c2dc643f54bf4a74b24b7fe','gate_items':len(packet),'eos_items':len(eos_private),'primary_eos_count':sum(x['primary']['eos'] for x in eos_private),'greedy_severe_count':sum(x['greedy_severe_repetition'] for x in private)})

if __name__=='__main__': main()
