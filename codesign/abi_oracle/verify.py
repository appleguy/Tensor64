#!/usr/bin/env python3
"""Reproduce SFT-A head stage + T75 from C-captured pre-final-norm hidden vectors, packed z3_head.bin,
the checkpoint's final norm gamma, and audit expected-t75.txt.  Usage:
  /opt/homebrew/bin/python3.11 verify.py [--cap DIR] [--export DIR] [--expected FILE] [--ckpt PT] [--json OUT]"""
import argparse, json, sys, json as _j
from pathlib import Path
import numpy as np
import oracle as o
P = Path('/Volumes/NVM/Tensor64-Private/working')
ap = argparse.ArgumentParser()
ap.add_argument('--cap', type=Path, default=P / 'b-wza2-t75-20261113-v2')
ap.add_argument('--export', type=Path, default=P / 'b-vi34-sft-rom/exp-e1')
ap.add_argument('--rom', type=Path, default=P / 'b-vi34-sft-rom')
ap.add_argument('--ckpt', type=Path, default=P / 'b-vi34-sft-rom/final-e1.pt')
ap.add_argument('--json', type=Path)
a = ap.parse_args()
rep = {}
rows = o.parse_expected((a.rom / 'expected-t75.txt').read_text())
prompt = _j.loads((a.rom / 'chat_prompt.json').read_text())['prompts'][0]['ids']
rep['expected_chain_bad'] = o.check_expected_chain(rows, prompt[-1])
rep['expected_rows'] = len(rows); rep['eos_rows'] = [r[0] for r in rows if r[2] == o.EOS][:3]
blob = (a.export / 'z3_head.bin').read_bytes()
A = o.decode_tiles(blob[:32768], blob[32768:33024], 128, 512)
B = o.decode_tiles(blob[33024:33024 + 1048576], blob[33024 + 1048576:], 16384, 128)
import torch
ck = torch.load(str(a.ckpt), map_location='cpu', weights_only=False, mmap=True)
sd = ck.get('model', ck.get('model_state_dict', ck))
key = ['final_norm.weight']
rep['final_norm_keys'] = key
gamma = sd[key[0]].float().numpy()
t = o.T75(); t.observe(prompt)
hist = []
rep['steps'] = []
for step in range(len(list(a.cap.glob('runtime.*.hidden')))):
    hid = np.fromfile(a.cap / f'runtime.{step}.hidden', '>f4' if False else '<f4')
    act, sc = o.rmsnorm_quant(hid, gamma)
    q6, sc2 = o.rank_head(A, B, act, sc)
    logits = o.q6_to_f(q6, sc2)
    cap = np.fromfile(a.cap / f'runtime.{step}.q6', '<i4')
    win = o.T75.select(t, q6)
    r = rows[step]
    rep['steps'].append(dict(step=step, q6_equal=bool(np.array_equal(q6, cap)), q6_unequal=int((q6 != cap).sum()),
                             crc_logits=f'{o.crc_f32be(logits):08x}', logits_equal=bool(np.array_equal(logits.view(np.uint32), np.fromfile(a.cap / f'runtime.{step}.logits', '<f4').view(np.uint32))),
                             expected_crc0=r[3][0], winner=win, expected_out=r[2]))
    t.observe([r[2]])
print(json.dumps(rep, indent=1))
if a.json: a.json.write_text(json.dumps(rep, indent=1))
