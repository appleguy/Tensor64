"""Inspect one reviewed training turn on a CPU CE checkpoint."""
import argparse, json
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from experiments.g2b_sft_design import templates as t
from experiments.g2b_sft_design.g2b_window_replay_binding import sha
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

p = argparse.ArgumentParser()
for arg in ('checkpoint', 'tokenizer', 'example'):
    p.add_argument('--'+arg, type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(4); torch.set_num_interop_threads(1)
tok = t.load_tokenizer(a.tokenizer); other = Tokenizer.from_file(str(a.tokenizer))
ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
assert ck['g2b_replay_tokenizer_sha256'] == sha(a.tokenizer)
model = T64CSHybrid(T64CSConfig(**ck['arch_config']))
model.load_state_dict(ck['model_state_dict'], strict=True); model.enable_qat(bool(ck.get('qat_enabled'))); model.eval()
qat = bool(ck.get('qat_enabled')); del ck
row = json.loads(a.example.read_text(encoding='utf8'))
messages = row['messages']; assert [m['role'] for m in messages] == ['user','assistant']
prompt, answer = (m['content'] for m in messages)
prefix = [t.BOS, t.USER, *t.text_ids(tok,prompt), t.EOT,t.ASSISTANT]
chat, labels = t.chat(tok, [('user',prompt),('assistant',answer)])
assert chat[:len(prefix)] == prefix
result = {'candidate_id':row['candidate_id'], 'tokenizer_sha256':sha(a.tokenizer), 'checkpoint_sha256':sha(a.checkpoint), 'control_ids':[tok.token_to_id(f'<|t64_{x}|>') for x in t.NAMES], 'prefix_equal':True, 'prefix_first_two':prefix[:2], 'prefix_last_two':prefix[-2:], 'prefix_tokens':len(prefix), 'qat':qat, 'steps':[]}
ids=prefix[:]
with torch.inference_mode():
    for _ in range(8):
        start=max(0,len(ids)-256); left=([t.PAD]*max(0,2-start)+ids[max(0,start-2):start])[-2:]
        logits,_=model(torch.tensor([ids[start:]]),left_ctx=torch.tensor([left]))
        vals, inds=logits[0,-1].float().topk(5)
        token=int(inds[0]); result['steps'].append({'id':token,'piece':tok.id_to_token(token),'top5':[[int(i),round(float(v),4)] for i,v in zip(inds,vals)]}); ids.append(token)
        if token in (t.EOS,t.EOT): break
    generated=ids[len(prefix):]
    result['decode_native']=tok.decode(generated,skip_special_tokens=False)
    result['decode_independent']=other.decode(generated,skip_special_tokens=False)
    result['roundtrip_ids']=tok.encode(result['decode_native'],add_special_tokens=False).ids
    assert len(chat)<=256
    logits,_=model(torch.tensor([chat]),left_ctx=torch.tensor([[t.PAD,t.PAD]]))
    l=torch.tensor(labels); losses=F.cross_entropy(logits[0].float(), l, reduction='none', ignore_index=t.IGNORE)
    answer_losses=losses[(l != t.IGNORE) & (l != t.EOS)]
    result['forced_answer_tokens']=len(answer_losses);result['forced_answer_nll']=float(answer_losses.mean()); result['forced_eos_nll']=float(losses[l==t.EOS][0])
    free=[]
    for j,step in enumerate(result['steps']):
        v=step['top5']; free.append(float(torch.logsumexp(torch.tensor([x[1] for x in v]),0)-v[0][1]))
    # Exact free-token NLL from a teacher-forced pass on its own continuation.
    x=ids[:-1]; logits,_=model(torch.tensor([x]),left_ctx=torch.tensor([[t.PAD,t.PAD]]))
    target=torch.tensor(generated); result['free_mean_nll']=float(F.cross_entropy(logits[0,len(prefix)-1:len(prefix)-1+len(generated)].float(),target))
print(json.dumps(result,ensure_ascii=True))
