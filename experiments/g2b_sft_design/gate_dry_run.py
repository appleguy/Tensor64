"""Pre-T75 greedy-only dry run using the staged, checkpoint-derived G3 host."""
from __future__ import annotations
import argparse, hashlib, json, os, struct, subprocess
from pathlib import Path
from experiments.g2b_sft_design import gate_host_stage, gate_packet, templates
from experiments.g2b_sft_design.export_checkpoint_intermediate import sha, TOKENIZER


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('export','checkpoint','architecture','tokenizer','out'): ap.add_argument('--'+n, type=Path, required=True)
    a=ap.parse_args(); export=a.export.resolve(); checkpoint=a.checkpoint.resolve(); arch=a.architecture.resolve(); tokpath=a.tokenizer.resolve(); out=a.out.resolve()
    if sha(tokpath)!=TOKENIZER or json.loads((export/'manifest.json').read_text())['tokenizer_sha256']!=TOKENIZER: raise ValueError('tokenizer pin mismatch')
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
        env=dict(os.environ,T64_G3_ASSETS=str(export),G2B_PROMPT_LEN=str(len(ids)),G2B_CAP=str(cap),G2B_EOS=str(eos))
        run=subprocess.run(args,env=env,check=True,capture_output=True,text=True)
        answer=[int(line) for line in run.stdout.splitlines()]
        if not answer or any(i<0 or i>=16384 for i in answer): raise ValueError('invalid host token stream')
        stop='eos' if answer[-1]==eos else 'cap'
        return answer,tok.decode(answer,skip_special_tokens=True),stop
    packet, private=gate_packet.prepare(sets['gate_panel.jsonl'],decode,eos)
    gate_packet.write_new(out/'blind.json',packet);gate_packet.write_new(out/'gate_private.json',private)
    _, eos_private=gate_packet.prepare(sets['should_terminate_eos.jsonl'],decode,eos)
    gate_packet.write_new(out/'eos_private.json',eos_private)
    gate_packet.write_new(out/'metadata.json',{'mode':'PRE-T75 GREEDY DRY RUN; NOT PRIMARY','checkpoint_sha256':sha(checkpoint),'export_manifest_sha256':sha(export/'manifest.json'),'gate_items':len(packet),'eos_items':len(eos_private),'primary_eos_count':sum(x['primary']['eos'] for x in eos_private),'greedy_severe_count':sum(x['greedy_severe_repetition'] for x in private)})

if __name__=='__main__': main()
