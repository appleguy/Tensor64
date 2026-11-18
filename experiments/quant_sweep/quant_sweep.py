#!/usr/bin/env python3
"""Host-only CPU quantization quality sweep (b-3t3gn).

  quant_sweep.py --sets DIR --out DIR --model NAME=PATH [--model ...] [--variants a,b] [--limit N] [--gen-limit G]

Per model and variant: held-out loss/bpb (teacher-forced answer NLL on the heldout200 set of
experiments/g2b_sft_design/retro_run/review), mean token KL(FP32 || variant), teacher-forced and greedy-decode
agreement with FP32, one sample text, bits/weight incl. scales.
Variants: fp32 bf16 int8_pc int4_8x64 int4_g64 gptq_g64 awq_g64 (gptq/awq = llmcompressor, OSS; W4 symmetric group 64,
calibrated on panel391 items that are NOT in heldout200). Weight-only fake-quant of nn.Linear weights; embeddings and
the tied lm_head stay bf16 (16 bit) unless --quant-head. Fake-quant variants run in FP32 compute so only the weights differ.
sets DIR = review-d640-5B/sets (fixed95.jsonl, panel391_ids.jsonl, heldout200_ids.jsonl)."""
import argparse, copy, json, math, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'g2b_sft_design/retro_run/review'))
from tiny_published_score import load, prompt_ids  # noqa: E402

ALL = ['fp32', 'w8', 'w6', 'w4', 'w4_noexc', 'w4_gptq']
LEGACY = {'int8_pc': (8, 0), 'int4_g64': (4, 64)}  # b-5fbif.11 re-runs of the old per-row / g64 variants (group 0 = per output row)
GROUP = 32
BITS = {'w8': 8, 'w6': 6, 'w4': 4, 'w4_noexc': 4, 'w4_gptq': 4}


def linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and m.in_features % GROUP == 0
            and not n.endswith('lm_head')]


def gq(w, bits, group=GROUP):
    """symmetric, one fp16 scale per `group` consecutive weights (flattened; group 0 = per output row), codes -2^(b-1)..2^(b-1)-1
    (scale uses qmax=2^(b-1)-1). The scale is floored at 2**-14 (fp16 min normal): a group with absmax/q below fp16's subnormal
    range (6e-8) otherwise rounds to scale 0 and 0/0 = NaN (Falcon mamba.in_proj layers 11, 22 each have 2 such rows)."""
    q = 2 ** (bits - 1) - 1
    g = w.float().reshape(w.shape[0], -1) if group == 0 else w.float().reshape(-1, group)
    s = (g.abs().amax(-1, keepdim=True) / q).clamp_min(2 ** -14).half().float()
    return (torch.round(g / s).clamp(-q - 1, q) * s).reshape(w.shape)


def build(path, variant, calib):
    """returns (model, ledger {param name: (numel, weight bits, scale count)}, info)"""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    info, led = {}, {}
    lins = linears(model)
    pn = {id(p): n for n, p in model.named_parameters()}
    def rec(p, bits):
        led[pn[id(p)]] = (p.numel(), bits, p.numel() // GROUP)
    if variant == 'fp32':
        return model, led, info
    emb = [model.get_input_embeddings().weight] + [m.weight for n, m in model.named_modules() if n.endswith('lm_head') and isinstance(m, torch.nn.Linear)]
    emb = list({id(p): p for p in emb}.values())  # tied head shares the embedding tensor
    with torch.no_grad():
        if variant in LEGACY:
            b, gs = LEGACY[variant]
            for _, m in lins:
                m.weight.copy_(gq(m.weight, b, gs)); led[pn[id(m.weight)]] = (m.weight.numel(), b, m.weight.numel() // gs if gs else m.weight.shape[0])
        if variant in ('w8', 'w6', 'w4', 'w4_noexc'):
            for _, m in lins:
                m.weight.copy_(gq(m.weight, BITS[variant])); rec(m.weight, BITS[variant])
        if variant == 'w4_noexc':  # control: every tensor incl. embeddings/head, Mamba conv/dt/A_log/D, norms, quantized to W4 g32
            for n, p in model.named_parameters():
                if n not in led and p.numel() % GROUP == 0:
                    p.copy_(gq(p, 4)); rec(p, 4)
        if variant == 'w4':
            for p in emb:
                p.copy_(gq(p, 8)); rec(p, 8)
    if variant != 'w4_gptq':
        return model, led, info
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from llmcompressor import oneshot
    from datasets import Dataset
    from llmcompressor.modifiers.quantization import GPTQModifier
    scheme = {'g': QuantizationScheme(targets=['Linear'], weights=QuantizationArgs(
        num_bits=4, type='int', symmetric=True, strategy='group', group_size=GROUP))}
    names = {n for n, _ in lins}
    ignore = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n not in names]
    mod = GPTQModifier(config_groups=scheme, ignore=ignore, dampening_frac=0.01)
    ds = Dataset.from_list([{'input_ids': x, 'attention_mask': [1] * len(x)} for x in calib])
    for pipe in ('sequential', 'basic'):
        try:
            oneshot(model=model, dataset=ds, recipe=[mod], num_calibration_samples=len(calib), max_seq_length=512,
                    pipeline=pipe, shuffle_calibration_samples=False)
            info['pipeline'] = pipe
            break
        except Exception as e:  # sequential tracing fails on some archs (hybrid mamba)
            info[f'{pipe}_error'] = f'{type(e).__name__}: {str(e)[:200]}'
            print(variant, pipe, 'failed:', info[f'{pipe}_error'], flush=True)
            if pipe == 'basic':
                raise
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
            mod = GPTQModifier(config_groups=scheme, ignore=ignore, dampening_frac=0.01)
    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(model, recurse=True)
    except Exception:
        pass
    model = model.to('cpu').float().eval()  # llmcompressor may leave the model on mps
    # move the calibrated weights into a clean fp32 model (drops llmcompressor wrappers/scale params)
    sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if 'scale' not in k and 'zero_point' not in k and 'g_idx' not in k}
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()}, strict=False)
    pn = {id(p): n for n, p in model.named_parameters()}
    lins = linears(model)  # modules of the reloaded model
    w = next(m for n, m in model.named_modules() if n in names).weight.detach().reshape(-1, GROUP)[0]
    info['gptq_grid_levels'] = int(w.unique().numel())
    emb = [model.get_input_embeddings().weight] + [m.weight for n, m in model.named_modules() if n.endswith('lm_head') and isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for _, m in lins:
            rec(m.weight, 4)
        for p in {id(p): p for p in emb}.values():
            p.copy_(gq(p, 8)); rec(p, 8)
    return model, led, info


def bits_per_weight(model, led, variant):
    total = sum(p.numel() for p in model.parameters())
    lin = {n for n, _ in model.named_modules()}
    qb = sum(n_ * b + s * 16 for n_, b, s in led.values())
    qn = sum(n_ for n_, _, _ in led.values())
    other = 32 * (total - qn) if variant == 'fp32' else 16 * (total - qn)  # unquantized tensors: bf16-equivalent 16 bit
    if variant == 'fp32':
        qb, qn = 0, 0
    ln = sum(led[k][0] for k in led if k.endswith('.weight') and k[:-7] in lin and isinstance(model.get_submodule(k[:-7]), torch.nn.Linear))
    lb = sum(led[k][0] * led[k][1] + led[k][2] * 16 for k in led if k.endswith('.weight') and k[:-7] in lin and isinstance(model.get_submodule(k[:-7]), torch.nn.Linear))
    return {'params_M': round(total / 1e6, 2), 'quant_weights_M': round(qn / 1e6, 2),
            'bpw_linear': round(lb / ln, 4) if ln else None, 'bpw_total': round((qb + other) / total, 4)}


@torch.no_grad()
def run(model, tok, items, cap, stops, gen_limit, ref=None, dt=torch.float32):
    rows, lps = [], []
    kl_s = ag_s = ntok = 0
    gens = []
    ng = 0
    for i, it in enumerate(items):
        p = prompt_ids(tok, it['question'])
        a = tok(it['answer'] if getattr(tok, 'chat_template', None) else ' ' + it['answer'], add_special_tokens=False)['input_ids']
        logits = model(torch.tensor([p + a])).logits[0, len(p) - 1:len(p) - 1 + len(a)].float().cpu()
        lp = torch.log_softmax(logits, -1)
        nats = -lp[torch.arange(len(a)), torch.tensor(a)].sum().item()
        r = {'id': it['id'], 'src': it['src'], 'n': len(a), 'nats': nats,
             'bpb': nats / math.log(2) / len(it['answer'].encode('utf8'))}
        if ref is not None:
            rl = ref['lp'][i]
            kl = (rl.exp() * (rl - lp)).sum(-1)
            r['kl'] = kl.mean().item(); r['tf_agree'] = (rl.argmax(-1) == lp.argmax(-1)).float().mean().item()
            kl_s += kl.sum().item(); ag_s += (rl.argmax(-1) == lp.argmax(-1)).sum().item(); ntok += len(a)
        else:
            lps.append(lp)
        if it['src'] == 'fixed95' and ng < gen_limit:
            ng += 1
            out = model.generate(torch.tensor([p]), max_new_tokens=cap, do_sample=False, eos_token_id=sorted(stops),
                                 pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else sorted(stops)[0])[0, len(p):].tolist()
            r['gen_ids'] = out; r['gen'] = tok.decode(out, skip_special_tokens=True)
            if ref is not None:
                ro = ref['gen'][i]; m = min(len(out), len(ro))
                r['gen_match'] = sum(x == y for x, y in zip(out, ro)) / max(1, max(len(out), len(ro)))
                d = next((k for k in range(m) if out[k] != ro[k]), m)
                r['gen_matched'] = sum(x == y for x, y in zip(out, ro)); r['gen_div'] = d; r['gen_ref_len'] = len(ro)
                r['gen_prefix'] = d / max(1, len(ro)) if (d < m or len(out) != len(ro)) else 1.0
        rows.append(r)
    return rows, lps, ntok, kl_s, ag_s


def summarize(rows, ntok, kl_s, ag_s, ref_run):
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    s = {'items': len(rows), 'tokens': sum(r['n'] for r in rows),
         'loss_nats_tok': sum(r['nats'] for r in rows) / sum(r['n'] for r in rows),
         'bpb': mean([r['bpb'] for r in rows])}
    if not ref_run:
        s.update(kl=kl_s / ntok, tf_agree=ag_s / ntok)
        g = [r for r in rows if 'gen_match' in r]
        if g:
            s.update(gen_items=len(g), gen_match=mean([r['gen_match'] for r in g]), gen_prefix=mean([r['gen_prefix'] for r in g]),
                     gen_matched_tokens=mean([r['gen_matched'] for r in g]), gen_first_div=mean([r['gen_div'] for r in g]),
                     gen_ref_len=mean([r['gen_ref_len'] for r in g]))
    smp = next((r for r in rows if 'gen' in r), None)
    s['sample'] = smp['gen'] if smp else None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', action='append', required=True, help='NAME=PATH')
    ap.add_argument('--variants', default=','.join(ALL)); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gen-limit', type=int, default=20); ap.add_argument('--cap', type=int, default=128)
    ap.add_argument('--calib', type=int, default=128); ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    fixed = load(a.sets / 'fixed95.jsonl'); panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = [r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')]
    fx = {r['id']: r for r in fixed}
    items = [fx[i] if i in fx else {**panel[i], 'src': 'panel391'} for i in held]
    assert len(items) == 200 and sum(r['src'] == 'fixed95' for r in items) == 95
    if a.limit:
        items = items[:a.limit]
    hs = set(held)
    calib_items = [r for k, r in panel.items() if k not in hs][:a.calib]
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in a.model:
        name, path = spec.split('=', 1)
        tok = AutoTokenizer.from_pretrained(path)
        stops = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>'))
                 if isinstance(t, int) and t >= 0 and t != tok.unk_token_id}
        calib = []
        for r in calib_items:
            ids = prompt_ids(tok, r['question']) + tok(r['answer'] if getattr(tok, 'chat_template', None) else ' ' + r['answer'], add_special_tokens=False)['input_ids']
            calib.append(ids[:512])
        sfile = a.out / f'{name}.summary.json'
        summ = json.loads(sfile.read_text()) if sfile.exists() else {}
        variants = a.variants.split(',')
        if 'fp32' not in variants:
            variants.insert(0, 'fp32')
        ref = None
        for v in variants:
            if v != 'fp32' and v in summ and summ[v].get('items') == len(items):
                continue
            t0 = time.time()
            model, led, info = build(path, v, calib)
            bpw = bits_per_weight(model, led, v)
            t1 = time.time()
            rows, lps, ntok, kl_s, ag_s = run(model, tok, items, a.cap, stops, a.gen_limit, ref)
            if v == 'fp32':
                ref = {'lp': lps, 'gen': [r.get('gen_ids', []) for r in rows]}
            s = summarize(rows, ntok, kl_s, ag_s, v == 'fp32')
            s.update(bpw, info=info, build_s=round(t1 - t0), eval_s=round(time.time() - t1), cap=a.cap)
            summ[v] = s
            (a.out / f'{name}.{v}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            sfile.write_text(json.dumps(summ, indent=1))
            print(name, v, {k: s[k] for k in s if k != 'sample'}, flush=True)
            del model


if __name__ == '__main__':
    main()
