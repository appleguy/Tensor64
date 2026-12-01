#!/usr/bin/env python3
"""Identity check: v3-style batched greedy (20 right-padded rows) must produce
byte-identical tokens to the single-sample greedy path (v1/v2/smoke style).
Mirrors g2a_generate_v3.py's loop for the greedy arm only. Limited to 4 threads
so the concurrent CE generation keeps the other cores."""
import json, sys, time
import torch
torch.set_num_threads(4)
from tokenizers import Tokenizers if False else None
from tokenizers import Tokenizer
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast

CK = '/Volumes/NVM/Tensor64-Private/sco340/ce-final-0fffd9c7.pt'
TOK = '/Volumes/NVM/Tensor64-Private/g2a_decoding/tok16k.json'
PROMPT_FILE = '/Volumes/NVM/Paperclip/workspaces/tensor64/sco339/UNCLEAN_prompt_rubric_v1.json'
STEPS = 24

tok = Tokenizer.from_file(TOK)
vocab = tok.get_vocab_size(with_added_tokens=True)
prompts = json.load(open(PROMPT_FILE))['prompts']

t0 = time.time()
ck = torch.load(CK, map_location='cpu', weights_only=True)
apply_qat_bits(int(ck.get('qat_bits', 4)))
model = build_model(ck['arch_config'])
model.load_state_dict(ck['model_state_dict'], strict=True)
model.enable_qat(bool(ck.get('qat_enabled', False)))
model.eval()
dev = torch.device('cpu')
model.to(dev)
del ck

def single_greedy(ids):
    """v1/v2/smoke single-sample greedy path."""
    hist = list(ids)
    out = []
    for _ in range(STEPS):
        x = torch.tensor([hist])
        left = torch.full((1, 2), vocab, dtype=torch.long)
        with bf16_autocast(dev):
            o = model(x, left_ctx=left)
        lg = (o[0] if isinstance(o, tuple) else o)[0, -1].float().clone()
        n = int(torch.argmax(lg).item())
        out.append(n)
        hist.append(n)
        if n == 0:
            break
    return out

def batched_greedy(rows):
    """v3 batched greedy path (greedy arm), all rows together."""
    r = [{'ids': list(r), 'done': False} for r in rows]
    for _ in range(STEPS):
        active = [i for i, q in enumerate(r) if not q['done']]
        if not active:
            break
        maxlen = max(len(r[i]['ids']) for i in active)
        x = torch.zeros(len(r), maxlen, dtype=torch.long)
        for i in active:
            x[i, :len(r[i]['ids'])] = torch.tensor(r[i]['ids'], dtype=torch.long)
        left = torch.full((len(r), 2), vocab, dtype=torch.long)
        with bf16_autocast(dev):
            o = model(x, left_ctx=left)
        la = (o[0] if isinstance(o, tuple) else o)
        for i in active:
            q = r[i]
            lg = la[i, len(q['ids']) - 1].float().clone()
            n = int(torch.argmax(lg).item())
            q['ids'].append(n)
            if n == 0:
                q['done'] = True
    return [q['ids'][len(rows[i]):] for i, q in enumerate(r)]

with torch.inference_mode():
    rows = [list(tok.encode(p['text'], add_special_tokens=False).ids) for p in prompts]
    single = [single_greedy(rows[i]) for i in (0, 5, 11)]
    batched_all = batched_greedy(rows)
    ok = True
    for i in (0, 5, 11):
        s, b = single[i], batched_all[i]
        match = s == b
        ok &= match
        print(f'row {i} (prompt {prompts[i]["id"]}, len {len(rows[i])}): single={len(s)} batched={len(b)} identical={match}', flush=True)
        if not match:
            for k in range(min(len(s), len(b))):
                if s[k] != b[k]:
                    print('  first diff at step', k, 'single', s[k], 'batched', b[k])
                    break
    print('IDENTITY_OK' if ok else 'IDENTITY_FAIL', f'({time.time()-t0:.0f}s total)', flush=True)
