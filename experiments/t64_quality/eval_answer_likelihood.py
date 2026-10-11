#!/usr/bin/env python3
"""Read-only, deterministic teacher-forced answer likelihood on candidate factual anchors.

Candidate questions are NOT certified gold. Scores are diagnostic only.
"""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_eval_lock(path):
    lock_path = path.with_suffix('.lock.json')
    if not lock_path.is_file():
        raise ValueError(f'missing evaluation lock: {lock_path}')
    lock = json.loads(lock_path.read_text())
    if lock.get('sha256') != digest(path):
        raise ValueError('evaluation lock SHA-256 mismatch')
    count = sum(bool(line.strip()) for line in path.read_text().splitlines())
    if lock.get('rows') != count:
        raise ValueError('evaluation lock row count mismatch')
    return lock


def score_answer(model, tokenizer, prompt, answer, device, max_context=512):
    import torch
    import torch.nn.functional as F
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    full = tokenizer(prompt + answer, add_special_tokens=False)['input_ids']
    if full[:len(prefix)] != prefix:
        raise ValueError('tokenizer boundary changed prefix; cannot score reliably')
    target = full[len(prefix):]
    if not prefix or not target:
        raise ValueError('empty prompt or target tokens')
    if len(full) > max_context:
        raise ValueError('sequence exceeds configured context; no silent truncation')
    with torch.inference_mode():
        logits = model(torch.tensor([full[:-1]], device=device))
        if isinstance(logits, tuple):
            logits = logits[0]
        logp = F.log_softmax(logits[0, len(prefix)-1:].float(), dim=-1)
        ids = torch.tensor(target, device=device).unsqueeze(-1)
        token_logp = logp.gather(-1, ids).squeeze(-1)
    return {'answer_tokens':len(target),'answer_nll':-token_logp.mean().item(), 'answer_log_likelihood':token_logp.sum().item()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--eval-set',type=Path,default=Path('training_material/retro_eval_210_v2.jsonl'))
    ap.add_argument('--tokenizer',default='data/tokenizer')
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--limit',type=int,default=12)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.limit<1: ap.error('limit must be positive')
    verify_eval_lock(args.eval_set)
    import torch
    from experiments.t64_quality.eval_persona_quality import load_model_from_checkpoint,load_tokenizer
    tokenizer=load_tokenizer(args.tokenizer)
    model,meta=load_model_from_checkpoint(args.checkpoint,torch.device(args.device),len(tokenizer))
    if hasattr(model,'enable_qat'): model.enable_qat(bool(meta.get('qat_enabled')))
    rows=[json.loads(line) for line in args.eval_set.read_text().splitlines() if line.strip()]
    results=[]
    for row in rows[:args.limit]:
        question=row['question'];answer=row['gold_answer']
        try:
            s=score_answer(model,tokenizer,'User: '+question+'\nAssistant: ',' '+answer,torch.device(args.device))
            results.append({'id':row['id'],**s})
        except ValueError as exc:
            results.append({'id':row['id'],'error':str(exc)})
    good=[r for r in results if 'answer_nll' in r]
    result={'status':'CANDIDATE_NOT_GOLD','checkpoint_sha256':digest(args.checkpoint),'eval_sha256':digest(args.eval_set),'checkpoint_meta':meta,'count':len(good),'mean_answer_nll':sum(r['answer_nll'] for r in good)/len(good) if good else None,'token_weighted_answer_nll':sum(r['answer_nll']*r['answer_tokens'] for r in good)/sum(r['answer_tokens'] for r in good) if good else None,'rows':results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'count':result['count'],'mean_answer_nll':result['mean_answer_nll'],'token_weighted_answer_nll':result['token_weighted_answer_nll'],'output':str(args.output)}))

if __name__=='__main__':main()
