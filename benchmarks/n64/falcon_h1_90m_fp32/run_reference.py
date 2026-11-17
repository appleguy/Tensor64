#!/usr/bin/env python3
"""Falcon-H1-Tiny-90M-Instruct host FP32 greedy reference for b-17tn6 (BF16 checkpoint upcast to FP32, CPU)."""
import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
S, out, msg, n_new = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
t = AutoTokenizer.from_pretrained(S)
m = AutoModelForCausalLM.from_pretrained(S, dtype=torch.float32).eval()
enc = t.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
p = enc["input_ids"][0].tolist()
if len(sys.argv) > 5 and sys.argv[5] == "count":
    print(len(p)); sys.exit()
with torch.no_grad():
    o = m.generate(**enc, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False)
g = o[0, len(p):].tolist()
json.dump({"model": "tiiuae/Falcon-H1-Tiny-90M-Instruct", "dtype": "float32 (BF16 upcast)", "prompt": msg, "prompt_token_ids": p,
           "generated_token_ids": g, "generated_text": t.decode(g, skip_special_tokens=False)}, open(out, "w"), indent=1)
print(len(p), len(g)); print(t.decode(g, skip_special_tokens=False))
