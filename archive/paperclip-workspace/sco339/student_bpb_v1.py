#!/usr/bin/env python3
"""UNCLEAN Stage A selection-only student BPB: independent 256-token resets.
Text targets scored once; EOS id 0 supplies reset context and is not scored.
No Stage B or lockbox data. No source text is written to the output.
"""
import argparse, hashlib, json, math, random
from pathlib import Path

PANEL_SHA='fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881'
RESIDUALS=['178 legacy train and 4 validation hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT disjointness unproven']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def windows(ids, vocab):
    if not ids or any(type(i) is not int or not 2 <= i < vocab for i in ids):
        raise ValueError('empty or special/out-of-range text token')
    for start in range(0,len(ids),256):
        y=ids[start:start+256]
        yield [0]+y[:-1],y

def panel(root, manifest):
    if digest(manifest)!=PANEL_SHA: raise ValueError('panel manifest hash mismatch')
    m=json.loads(manifest.read_text(encoding='utf8'))
    if m.get('label')!='UNCLEAN' or m.get('data_role')!='selection' or m.get('documents')!=499 or m.get('unique_utf8_bytes')!=2588362: raise ValueError('panel role/count mismatch')
    rows=[]; seen=set(); total=0
    for row in m['documents_manifest']:
        rel=row['normalized_path']
        if not __import__('re').fullmatch(r'items/[0-9]{6}\.normalized',rel): raise ValueError('unsafe document path')
        p=root.joinpath(*rel.split('/'))
        if p.is_symlink() or not p.is_file(): raise ValueError('document missing or linked')
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['normalized_sha256'] or len(raw)!=row['utf8_bytes']: raise ValueError('document bytes mismatch')
        key=row['item_key_sha256']
        if key in seen: raise ValueError('duplicate item')
        seen.add(key); total+=len(raw); rows.append((key,raw.decode('utf8','strict'),len(raw)))
    if len(rows)!=499 or total!=2588362: raise ValueError('panel size mismatch')
    return rows

def interval(rows, seed=339, n=10000):
    if not rows or any(x['bytes']<=0 or not math.isfinite(x['nll_nats']) for x in rows): raise ValueError('invalid per-document scores')
    rng=random.Random(seed); size=len(rows); samples=[]
    for _ in range(n):
        picks=[rows[rng.randrange(size)] for _ in range(size)]
        samples.append(math.fsum(x['nll_nats'] for x in picks)/(math.log(2)*sum(x['bytes'] for x in picks)))
    samples.sort(); return [samples[int(.025*(n-1))],samples[int(.975*(n-1))]]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--panel-root',type=Path,required=True);ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--tokenizer',type=Path,required=True);ap.add_argument('--tokenizer-sha',required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--checkpoint-sha',required=True);ap.add_argument('--arm',choices=['CE','KD','8K'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); args=ap.parse_args()
    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast
    if args.out.exists(): raise FileExistsError(args.out)
    if digest(args.tokenizer)!=args.tokenizer_sha or digest(args.checkpoint)!=args.checkpoint_sha: raise ValueError('input hash mismatch')
    docs=panel(args.panel_root,args.manifest); tok=Tokenizer.from_file(str(args.tokenizer)); vocab=tok.get_vocab_size(with_added_tokens=True)
    if tok.token_to_id('<|endoftext|>')!=0: raise ValueError('EOS/BOS reset token mismatch')
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if ck.get('arch')!='t64cs_hybrid' or ck['arch_config']['vocab_size']!=vocab: raise ValueError('checkpoint/tokenizer mismatch')
    apply_qat_bits(int(ck.get('qat_bits',4))); model=build_model(ck['arch_config']);model.load_state_dict(ck['model_state_dict'],strict=True);model.enable_qat(bool(ck.get('qat_enabled',False)))
    meta={'step':ck.get('step'),'qat_enabled':bool(ck.get('qat_enabled',False))};del ck
    device=torch.device(args.device);model.to(device).eval(); results=[]
    with torch.inference_mode():
        for key,text,nbytes in docs:
            ids=list(tok.encode(text,add_special_tokens=False).ids)
            if tok.decode(ids,skip_special_tokens=False).encode('utf8')!=text.encode('utf8'): raise ValueError('tokenizer roundtrip mismatch')
            nll=0.; count=0
            for x,y in windows(ids,vocab):
                xt=torch.tensor([x],dtype=torch.long,device=device); yt=torch.tensor(y,dtype=torch.long,device=device)
                left=torch.full((1,2),vocab,dtype=torch.long,device=device)
                with bf16_autocast(device): out=model(xt,left_ctx=left)
                logits=out[0] if isinstance(out,tuple) else out
                loss=torch.nn.functional.cross_entropy(logits.float().reshape(-1,vocab),yt,reduction='sum')
                v=loss.item()
                if not math.isfinite(v): raise ValueError('nonfinite loss')
                nll+=v;count+=len(y)
            if count!=len(ids): raise ValueError('target coverage mismatch')
            results.append({'item_key_sha256':key,'bytes':nbytes,'tokens':count,'nll_nats':nll})
    if digest(args.checkpoint)!=args.checkpoint_sha or digest(args.tokenizer)!=args.tokenizer_sha: raise ValueError('inputs changed')
    total=math.fsum(x['nll_nats'] for x in results); nbytes=sum(x['bytes'] for x in results)
    result={'label':'UNCLEAN','residuals':RESIDUALS,'arm':args.arm,'checkpoint_sha256':args.checkpoint_sha,'tokenizer_sha256':args.tokenizer_sha,'panel_manifest_sha256':PANEL_SHA,'policy':'256-token reset, EOS0 as BOS, no EOS target, exact-once text token targets','model':meta,'documents':results,'bytes':nbytes,'bits_per_byte':total/(math.log(2)*nbytes),'bootstrap_95_percent':interval(results),'bootstrap_seed':339,'bootstrap_resamples':10000}
    with args.out.open('x',encoding='utf8') as f: json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
