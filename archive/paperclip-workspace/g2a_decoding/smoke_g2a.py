#!/usr/bin/env python3
"""Smoke: load CE on CPU, generate 16 tokens on one prompt under each of the 8 arms' decode paths."""
import time, sys
sys.path.insert(0, '/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding')
import torch
from tokenizers import Tokenizer
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast
from g2a_generate_v2 import ARMS, CHAT_TEMPLATE, nucleus_mask

CK = '/Volumes/NVM/Tensor64-Private/sco340/ce-final-0fffd9c7.pt'
TOK = '/Volumes/NVM/Tensor64-Private/g2a_decoding/tok16k.json'
PROMPT = 'Explain why the Moon appears to change shape during a month.'

t0 = time.time()
tok = Tokenizer.from_file(TOK)
vocab = tok.get_vocab_size(with_added_tokens=True)
print('vocab', vocab, flush=True)
ck = torch.load(CK, map_location='cpu', weights_only=True)
print('arch', ck.get('arch'), 'vocab_size', ck['arch_config']['vocab_size'], 'max_seq_len', ck['arch_config'].get('max_seq_len'), 'qat', ck.get('qat_bits'), ck.get('qat_enabled'), 'step', ck['arch_config'].get('step'), flush=True)
apply_qat_bits(int(ck.get('qat_bits', 4)))
model = build_model(ck['arch_config'])
model.load_state_dict(ck['model_state_dict'], strict=True)
model.enable_qat(bool(ck.get('qat_enabled', False)))
model.eval()
maxctx = int(ck['arch_config'].get('max_seq_len', 512))
del ck
ids = list(tok.encode(PROMPT, add_special_tokens=False).ids)
print('prompt tokens', len(ids), flush=True)
dev = torch.device('cpu')
model.to(dev)
with torch.inference_mode():
    for arm in ARMS:
        torch.manual_seed(1234)
        hist = list(ids); gen = []
        nb = {}
        t1 = time.time()
        for _ in range(128):
            x = torch.tensor([hist])
            left = torch.full((1, 2), vocab, dtype=torch.long)
            with bf16_autocast(dev):
                out = model(x, left_ctx=left)
            logits = (out[0] if isinstance(out, tuple) else out)[0, -1].float().clone()
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite')
            if arm['rep']:
                pen = arm['rep']
                for t in set(hist):
                    v = logits[t].item()
                    logits[t] = v / pen if v > 0 else v * pen
            if arm['norep']:
                n = arm['norep']; k = n - 1
                if len(hist) >= k:
                    forb = nb.get(tuple(hist[-k:]), frozenset())
                    if forb:
                        idx = torch.tensor(sorted(forb), dtype=torch.long)
                        logits[idx] = torch.full_like(logits[idx], -1e9)
            if arm['do_sample']:
                logits = logits / arm['temperature']
                logits[~nucleus_mask(logits, arm['top_p'])] = float('-inf')
                nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            else:
                nxt = int(torch.argmax(logits).item())
            gen.append(nxt)
            hist.append(nxt)
            if arm['norep']:
                k = arm['norep'] - 1
                if len(hist) >= k + 1:
                    nb.setdefault(tuple(hist[-(k+1):-1]), set()).add(nxt)
            if nxt == 0:
                break
        dt = time.time() - t1
        print(arm['name'], 'steps', len(gen), f'{dt:.2f}s', tok.decode(gen)[:60].replace('\n', ' | '), flush=True)
print('total', f'{time.time()-t0:.1f}s', flush=True)
