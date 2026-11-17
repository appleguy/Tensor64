#!/usr/bin/env python3
"""Publisher-intended small-prompt study (b-5fbif.2).
  pc_study.py quant4 --path P --name N --out DIR   (qsweep venv w/ llmcompressor: GPTQ g64 -> state dict .pt)
  pc_study.py run --path P --name N --w4 FILE.pt --out DIR.jsonl [--monad-nothink]
Variants: fp32, int8 (per-output-row RTN, nn.Linear only; Mamba conv/dt/A_log/D, norms, embeddings stay fp32), w4 (gptq_g64, weights from quant_sweep.build).
Quant code is reused from tools/quant_sweep.py (t64-monad-port, a2f62985). Greedy, new tokens = min(36, 64 - templated prompt len), so prompt+answer <= 64."""
import argparse, json, os, sys
from pathlib import Path
import torch

QS = os.environ.get('QS_TOOLS', '/Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-monad-port/tools')
sys.path.insert(0, QS)
sys.path.insert(0, str(Path(__file__).parent))
import quant_sweep as qs  # noqa: E402
from prompts import FALCON, MONAD  # noqa: E402

SETS = Path('/Volumes/NVM/AI_Agent_Runtime/tmp/int4_sft_qat_score/sets')
MAXNEW, MAXPROMPT = 36, 28


def encode(tok, q, mode):
    ids = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, tokenize=True, return_dict=True)['input_ids']
    if mode == 'prefill':  # Monad: template already ends '<think>\n'; close the empty reasoning block
        ids = ids + tok('</think>\n', add_special_tokens=False)['input_ids']
    return ids


def stops_of(tok):
    return {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>'))
            if isinstance(t, int) and t >= 0 and t != tok.unk_token_id}


def quant4(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.path)
    held = {json.loads(l)['id'] for l in open(SETS / 'heldout200_ids.jsonl')}
    panel = [json.loads(l) for l in open(SETS / 'panel391_ids.jsonl')]
    items = [r for r in panel if r['id'] not in held][:128]
    calib = [(qs.prompt_ids(tok, r['question']) + tok(r['answer'] if getattr(tok, 'chat_template', None) else ' ' + r['answer'], add_special_tokens=False)['input_ids'])[:512] for r in items]
    model, nq, sb, wb, info = qs.build(a.path, 'gptq_g64', False, calib)
    sd = {k: v for k, v in model.state_dict().items()}
    torch.save(sd, a.out / f'{a.name}.gptq_g64.pt')
    print(a.name, 'quantized', nq, info)


def load_variant(path, v, w4):
    from transformers import AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    except TypeError:  # transformers 4.x
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    if v == 'int8':
        with torch.no_grad():
            for _, l in qs.linears(m, False):
                l.weight.copy_(qs.q_int8_pc(l.weight.float()))
    elif v == 'w4':
        print(m.load_state_dict(torch.load(w4), strict=False))
    return m


@torch.no_grad()
def gen(m, ids, stops):
    out = m.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=min(MAXNEW, 64 - len(ids)), eos_token_id=sorted(stops), pad_token_id=sorted(stops)[0])[0, len(ids):].tolist()
    return out


def run(a):
    from transformers import AutoTokenizer
    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(a.path)
    ct = Path(a.path) / 'chat_template.json'
    if not getattr(tok, 'chat_template', None) and ct.exists():
        tok.chat_template = json.load(open(ct))['chat_template']
    stops = stops_of(tok)
    prompts = FALCON if a.name == 'falcon' else MONAD
    modes = ['template', 'prefill'] if a.name == 'monad' else ['template']
    rows = []
    for v in ['fp32', 'int8', 'w4']:
        m = load_variant(a.path, v, a.w4)
        for mode in modes:
            for i, q in enumerate(prompts):
                ids = encode(tok, q, mode)
                assert len(ids) <= 40, (q, len(ids))  # Monad's template alone is ~23 tokens; context stays <=64 via the max_new cap below
                g = gen(m, ids, stops)
                print(v, mode, i, len(g), flush=True)
                rows.append({'model': a.name, 'variant': v, 'mode': mode, 'i': i, 'prompt': q, 'prompt_len': len(ids), 'gen_ids': g,
                             'text': tok.decode(g, skip_special_tokens=False)})
        print(v, 'done', flush=True)
    ref = {(r['mode'], r['i']): r['gen_ids'] for r in rows if r['variant'] == 'fp32'}
    for r in rows:
        f, g = ref[(r['mode'], r['i'])], r['gen_ids']
        n = max(len(f), len(g)) or 1
        r['gen_match'] = sum(x == y for x, y in zip(f, g)) / n
        p = 0
        while p < min(len(f), len(g)) and f[p] == g[p]:
            p += 1
        r['gen_prefix'] = p
        r['exact'] = f == g
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w') as fh:
        for r in rows:
            fh.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--path', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--w4')
    a = ap.parse_args()
    (quant4 if a.cmd == 'quant4' else run)(a)
