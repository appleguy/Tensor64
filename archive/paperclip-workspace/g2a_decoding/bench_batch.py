#!/usr/bin/env python3
"""Microbenchmark: batched (20 prompts) vs single greedy step cost on CE."""
import time, sys
import torch
from tokenizers import Tokenizer
from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast

CK = '/Volumes/NVM/Tensor64-Private/sco340/ce-final-0fffd9c7.pt'
TOK = '/Volumes/NVM/Tensor64-Private/g2a_decoding/tok16k.json'
PROMPTS = [
    "Explain why the Moon appears to change shape during a month.",
    "What is the difference between weather and climate?",
    "Give two ways to make a meeting more useful for its participants.",
    "Write a short story about a robot finding a lost library book.",
    "Summarize the water cycle in three sentences.",
    "If a train travels 60 miles in one hour, how far does it travel in three hours at the same speed?",
    "Describe one advantage and one disadvantage of using a bicycle for commuting.",
    "Explain what a computer program is to a curious ten-year-old.",
    "List three ingredients that might go into a vegetable soup.",
    "Why do plants need light?",
    "Write a polite note asking to reschedule an appointment.",
    "What is the capital of France?",
    "Describe a simple method for organizing a collection of books.",
    "Explain how shadows change when a light moves closer to an object.",
    "A box holds four red balls and three blue balls. How many balls are in the box?",
    "Give a brief explanation of what a map legend is for.",
    "Suggest a friendly activity for a rainy afternoon indoors.",
    "What should someone do when they are unsure whether a claim is true?",
    "Write two sentences describing a quiet beach at sunrise.",
    "Explain the difference between saving a file and deleting a file.",
]

tok = Tokenizer.from_file(TOK)
vocab = tok.get_vocab_size(with_added_tokens=True)
ck = torch.load(CK, map_location='cpu', weights_only=True)
apply_qat_bits(int(ck.get('qat_bits', 4)))
model = build_model(ck['arch_config'])
model.load_state_dict(ck['model_state_dict'], strict=True)
model.enable_qat(bool(ck.get('qat_enabled', False)))
model.eval()
dev = torch.device('cpu')
model.to(dev)
rows = [list(tok.encode(t, add_special_tokens=False).ids) for t in PROMPTS]
print('row lens', [len(r) for r in rows], flush=True)

def forward_step(batch_ids, lens):
    maxlen = max(lens)
    x = torch.zeros(len(batch_ids), maxlen, dtype=torch.long)
    for i, r in enumerate(batch_ids):
        x[i, :len(r)] = torch.tensor(r)
    left = torch.full((len(batch_ids), 2), vocab, dtype=torch.long)
    with torch.inference_mode(), bf16_autocast(dev):
        out = model(x, left_ctx=left)
    logits = (out[0] if isinstance(out, tuple) else out)
    return [logits[i, lens[i]-1].float() for i in range(len(batch_ids))]

with torch.inference_mode():
    # single-row warmup + timed
    t0 = time.time()
    r0 = list(rows[0])
    for _ in range(10):
        x = torch.tensor([r0]); left = torch.full((1,2), vocab, dtype=torch.long)
        with bf16_autocast(dev): out = model(x, left_ctx=left)
        lg = (out[0] if isinstance(out,tuple) else out)[0,-1].float()
        r0.append(int(torch.argmax(lg).item()))
    t_single_10 = time.time() - t0

    # batched timed
    t0 = time.time()
    for _ in range(10):
        lns = [len(r) for r in rows]
        logs = forward_step(rows, lns)
        for i, lg in enumerate(logs):
            rows[i].append(int(torch.argmax(lg).item()))
    t_batch_10 = time.time() - t0

print(f'single: {t_single_10/10*1000:.1f} ms/step (1 row)')
print(f'batch : {t_batch_10/10*1000:.1f} ms/step (20 rows) = {t_batch_10/10*1000/20:.1f} ms/row/step')
est = t_batch_10/10 * 128 * 8 * 2 * 3  # steps x arms x formats x checkpoints (greedy-class cost approx)
print(f'est full 960-sample run (batched, 128 steps each): {est/3600:.1f} h')
