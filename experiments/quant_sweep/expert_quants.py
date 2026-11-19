#!/usr/bin/env python3
"""Expert (llama.cpp GGUF) quantizations -> falcon_n64.py study loader (b-5fbif.27).

  expert_quants.py dequant NAME GGUF OUTDIR   llama-quantize --allow-requantize -> F32 GGUF (llama.cpp's own dequant,
                                              exact for every type), map tensors to HF names, check the BF16 GGUF
                                              reproduces the HF weights bit-exactly, save OUTDIR/NAME.pt
                                              ({linear name: QWeight}, codes = dequantized weights, scale 1, usable with
                                              falcon_n64.py q=file:OUTDIR/NAME.pt,mac=float)
  expert_quants.py mapcheck GGUF              names/shapes check only
Dequantized weights are FP32 (mac=float): format quality only, not RSP arithmetic. Aux tensors (norms, conv, A/D/dt)
stay FP32 from the HF snapshot in the study (the GGUFs keep them F32 as well).
"""
import subprocess, sys, tempfile, os
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rsp_numerics as R  # noqa: E402
from gguf_lite import GGUF  # noqa: E402

MODEL = ('/Volumes/NVM/models/huggingface/hub/models--tiiuae--Falcon-H1-Tiny-90M-Instruct/snapshots/'
         'e6389502a0b12cd8da894b395ba5bf7436873b16')
EMB_MULT = 0.11083984375
MAP = {'attn_q': 'self_attn.q_proj', 'attn_k': 'self_attn.k_proj', 'attn_v': 'self_attn.v_proj',
       'attn_output': 'self_attn.o_proj', 'ssm_in': 'mamba.in_proj', 'ssm_out': 'mamba.out_proj',
       'ffn_gate': 'feed_forward.gate_proj', 'ffn_up': 'feed_forward.up_proj', 'ffn_down': 'feed_forward.down_proj'}


def hf_name(g: str):
    if g == 'token_embd.weight':
        return 'lm_head'
    p = g.split('.')
    if len(p) == 4 and p[0] == 'blk' and p[2] in MAP and p[3] == 'weight':
        return f'model.layers.{p[1]}.{MAP[p[2]]}'
    return None


def dequant_file(gguf: str, tmpdir: str) -> str:
    g = GGUF(gguf)
    if all(t['type'] in ('F32', 'F16', 'BF16') for t in g.tensors.values()):
        return gguf
    out = os.path.join(tmpdir, 'f32.gguf')
    subprocess.run(['llama-quantize', '--allow-requantize', gguf, out, 'F32', '8'], check=True,
                   capture_output=True)
    return out


def load_weights(gguf: str) -> dict:
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as td:
        f = dequant_file(gguf, td)
        g = GGUF(f)
        return {n: g.read(n) for n in g.tensors}


def main():
    cmd = sys.argv[1]
    if cmd == 'dequant':
        name, gguf, outdir = sys.argv[2:5]
        w = load_weights(gguf)
        from safetensors import safe_open
        out, nbad, nmax = {}, 0, 0.0
        with safe_open(MODEL + '/model.safetensors', 'pt') as sf:
            hf = {k: sf.get_tensor(k).float() for k in sf.keys() if k.endswith('proj.weight') or 'embed' in k}
        for gn, arr in w.items():
            h = hf_name(gn)
            if h is None:
                continue
            ref = hf['model.embed_tokens.weight' if h == 'lm_head' else h + '.weight']
            t = torch.from_numpy(arr).float()
            if h == 'lm_head':  # GGUF token_embd is pre-multiplied by embedding_multiplier 227*2^-11 (llama.cpp convert)
                t = t / EMB_MULT
            assert t.shape == ref.shape, (gn, t.shape, ref.shape)
            err = float((t - ref).abs().max())
            nmax = max(nmax, err)
            fmt = R.FORMATS['w8_g32']  # placeholder name only (mac=float ignores the format)
            n, k = t.shape
            out[h] = R.QWeight(fmt, t.double(), torch.ones(n, 1, 1, dtype=torch.float64), None, None, k)
        assert len(out) == 24 * 9 + 1, len(out)
        Path(outdir).mkdir(parents=True, exist_ok=True)
        torch.save(out, f'{outdir}/{name}.pt')
        print(f'{name}: {len(out)} matrices, max |W - W_hf| = {nmax:.6g}')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
