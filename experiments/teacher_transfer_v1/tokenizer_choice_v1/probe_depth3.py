#!/usr/bin/env python3
"""Read-only recurrence probe on the tokenizer selection panel."""
import argparse, json, math, random
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
def generate(model, tok, prompt, device, context=256, limit=96):
    ids = [0, 5, *tok.encode(prompt, add_special_tokens=False).ids, 2, 6]
    generated = []
    for _ in range(limit):
        start = max(0, len(ids)-context)
        left = ([3]*max(0,2-start)+ids[max(0,start-2):start])[-2:]
        with torch.inference_mode(): logits, _ = model(torch.tensor([ids[start:]]), left_ctx=torch.tensor([left]))
        token = int(logits[0,-1].argmax())
        if token in (1,2): break
        ids.append(token); generated.append(token)
    return {'answer': tok.decode(generated, skip_special_tokens=True), 'tokens':len(generated), 'stop':token if token in (1,2) else None}

PANEL_SHA = '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957'

def score(model, tok, row):
    p = tok.encode(row['prompt'], add_special_tokens=False).ids
    a = tok.encode(row['answer'], add_special_tokens=False).ids
    if not a or any(i < 9 for i in p+a): raise ValueError('invalid text tokens')
    ids = [0,5,*p,2,6,*a,1]; first = 4+len(p); last = first+len(a)
    nll = 0.; eos = None; t = first
    while t <= last:
        start = max(0,t-256); end = min(len(ids)-1,start+256); stop = min(last+1,end+1)
        left = ([3]*max(0,2-start)+ids[max(0,start-2):start])[-2:]
        with torch.inference_mode(): logits,_ = model(torch.tensor([ids[start:end]]), left_ctx=torch.tensor([left]))
        losses = F.cross_entropy(logits[0,t-1-start:stop-1-start,:].float(),torch.tensor(ids[t:stop]),reduction='none').tolist()
        for pos, loss in zip(range(t,stop), losses):
            if pos == last: eos = loss
            else: nll += loss
        t = stop
    return {'nll':nll,'bytes':len(row['answer'].encode()),'tokens':len(a),'eos':eos,'kind':row['kind']}

def summarize(rows):
    def calc(rs):
        return {'bpb':sum(r['nll'] for r in rs)/math.log(2)/sum(r['bytes'] for r in rs), 'eos_nll':sum(r['eos'] for r in rs)/len(rs), 'mean_answer_tokens':sum(r['tokens'] for r in rs)/len(rs)}
    return {'total':calc(rows),'topics':{k:calc([r for r in rows if r['kind']==k]) for k in sorted({r['kind'] for r in rows})}}

def main():
    p=argparse.ArgumentParser()
    for arg in ('checkpoint','tokenizer','panel','output'): p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--threads',type=int,default=4); args=p.parse_args()
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    if sha(args.panel)!=PANEL_SHA: raise ValueError('panel mismatch')
    tok=load_tokenizer(args.tokenizer); ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('g2b_replay_tokenizer_sha256') != sha(args.tokenizer): raise ValueError('tokenizer mismatch')
    cfg=T64CSConfig(**ck['arch_config'])
    if (cfg.n_groups,cfg.n_physical_layers,cfg.group_loop_counts,cfg.route_mode,cfg.kv_share_loops,cfg.loop_inject)!=(5,2,(2,)*5,'per_layer',True,False): raise ValueError('unsupported geometry')
    model=T64CSHybrid(cfg); model.load_state_dict(ck['model_state_dict'],strict=True); model.enable_qat(bool(ck.get('qat_enabled'))); model.eval(); del ck
    rows=[json.loads(x) for x in args.panel.open(encoding='utf8') if x.strip()]
    probes=[]
    with torch.inference_mode():
        for row in rows[:3]:
            ids=[0,5,*tok.encode(row['prompt'],add_special_tokens=False).ids,2,6][-256:]
            probes.append((ids,model(torch.tensor([ids]),left_ctx=torch.tensor([[3,3]]))[0].clone()))
    old=model.step_embed.weight.detach(); expanded=torch.stack([old[4*g+2*min(r,1)+l] for g in range(5) for r in range(3) for l in range(2)])
    model.step_embed=torch.nn.Embedding.from_pretrained(expanded); cfg.loops=3; cfg.loops_per_group=(3,)*5; model.active_loops=2
    with torch.inference_mode():
        for ids,expected in probes:
            actual=model(torch.tensor([ids]),left_ctx=torch.tensor([[3,3]]))[0]
            if not torch.equal(actual,expected): raise RuntimeError('depth 2 identity failed')
    args.output.mkdir(parents=True,exist_ok=True)
    results={}
    for depth in (2,3):
        model.active_loops=depth; scored=[]
        with (args.output / f'rows-{depth}.jsonl').open('w',encoding='utf8') as out:
            for i,row in enumerate(rows):
                r=score(model,tok,row); scored.append(r); out.write(json.dumps(r)+'\n'); out.flush()
                if i%20==0: print(depth,i,flush=True)
        results[str(depth)]=summarize(scored)
        with (args.output / f'generations-{depth}.jsonl').open('w',encoding='utf8') as out:
            for i,row in enumerate(rows[:20]):
                out.write(json.dumps({'index':i,**generate(model,tok,row['prompt'],'cpu')},ensure_ascii=False)+'\n');out.flush()
    # Preserve paired document resampling and the original byte denominator.
    paired=[]
    for d in (2,3):
        paired.append([json.loads(x) for x in (args.output/f'rows-{d}.jsonl').read_text().splitlines()])
    rng=random.Random(1996); diffs=[]; n=len(rows)
    for _ in range(10000):
        ix=[rng.randrange(n) for _ in range(n)]; denom=sum(paired[0][i]['bytes'] for i in ix)*math.log(2)
        diffs.append(sum(paired[1][i]['nll']-paired[0][i]['nll'] for i in ix)/denom)
    diffs.sort(); results.update(identity=True, checkpoint_sha256=sha(args.checkpoint), tokenizer_sha256=sha(args.tokenizer),panel_sha256=PANEL_SHA, delta_3_minus_2_ci95=[diffs[250],diffs[9750]])
    (args.output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__': main()
