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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'experiments/g2b_sft_design/retro_run/review'))
from tiny_published_score import load, prompt_ids  # noqa: E402

ALL = ['fp32', 'bf16', 'int8_pc', 'int4_8x64', 'int4_g64', 'gptq_g64', 'awq_g64']
GROUP = 64


def linears(model, quant_head):
    out = []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and m.in_features % GROUP == 0 and m.out_features % 8 == 0:
            if n.endswith('lm_head') and not quant_head:
                continue
            out.append((n, m))
    return out


def q_int8_pc(w):
    s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().float()
    return torch.round(w / s).clamp(-128, 127) * s


def q_int4_g64(w):
    g = w.reshape(w.shape[0], -1, GROUP)
    s = (g.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12).half().float()
    return (torch.round(g / s).clamp(-8, 7) * s).reshape(w.shape)


def q_int4_8x64(w):
    """Repo ABI (scripts/export_cdb3_x5v6_v1.quantize_matrix, build_heldout_x5_v6): column-group-major 8x64 tiles,
    scale = max(absmax/7, 1/32768) stored as Q0.15 (round-half-even, clipped 1..32767), codes round to -8..7."""
    r, c = w.shape
    t = w.reshape(r // 8, 8, c // 64, 64).permute(0, 2, 1, 3)
    s = (t.abs().amax((-2, -1), keepdim=True) / 7).clamp_min(1 / 32768)
    s = torch.round(s * 32768).clamp(1, 32767) / 32768
    q = torch.round(t / s).clamp(-8, 7) * s
    return q.permute(0, 2, 1, 3).reshape(r, c)


# (fn, weight bits, scale bits per scale, weights per scale)
RTN = {'int8_pc': (q_int8_pc, 8, 16, None), 'int4_g64': (q_int4_g64, 4, 16, 64), 'int4_8x64': (q_int4_8x64, 4, 16, 512)}


def build(path, variant, quant_head, calib):
    """returns (model, quantized weight count, extra bits for scales, info)"""
    from transformers import AutoModelForCausalLM
    dt = torch.bfloat16 if variant == 'bf16' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dt).eval()
    info = {}
    lins = linears(model, quant_head)
    nq = sum(m.weight.numel() for _, m in lins)
    if variant in ('fp32', 'bf16'):
        return model, 0, 0, 16 if variant == 'bf16' else 32, info
    if variant in RTN:
        fn, bits, sbits, per = RTN[variant]
        sc = 0
        with torch.no_grad():
            for _, m in lins:
                m.weight.copy_(fn(m.weight.float()))
                sc += m.weight.shape[0] if per is None else m.weight.numel() // per
        return model, nq, sc * sbits, bits, info
    # calibrated 4-bit: llmcompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from llmcompressor import oneshot
    from datasets import Dataset
    scheme = {'g': QuantizationScheme(targets=['Linear'], weights=QuantizationArgs(
        num_bits=4, type='int', symmetric=True, strategy='group', group_size=GROUP))}
    names = {n for n, _ in lins}
    ignore = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n not in names]
    if variant == 'gptq_g64':
        from llmcompressor.modifiers.quantization import GPTQModifier
        mod = GPTQModifier(config_groups=scheme, ignore=ignore, dampening_frac=0.01)
    else:
        from llmcompressor.modifiers.transform.awq import AWQModifier
        from llmcompressor.modifiers.quantization import QuantizationModifier
        mod = [AWQModifier(), QuantizationModifier(config_groups=scheme, ignore=ignore)]  # AWQ smoothing, then RTN g64
    ds = Dataset.from_list([{'input_ids': x, 'attention_mask': [1] * len(x)} for x in calib])
    for pipe in ('sequential', 'basic'):
        try:
            oneshot(model=model, dataset=ds, recipe=mod if isinstance(mod, list) else [mod], num_calibration_samples=len(calib), max_seq_length=512,
                    pipeline=pipe, shuffle_calibration_samples=False)
            info['pipeline'] = pipe
            break
        except Exception as e:  # sequential tracing fails on some archs (hybrid mamba)
            info[f'{pipe}_error'] = f'{type(e).__name__}: {str(e)[:200]}'
            print(variant, pipe, 'failed:', info[f'{pipe}_error'], flush=True)
            if pipe == 'basic':
                raise
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
            mod = copy.deepcopy(mod)
    try:
        from accelerate.hooks import remove_hook_from_module
        remove_hook_from_module(model, recurse=True)
    except Exception:
        pass
    model = model.to('cpu').float().eval()  # llmcompressor may leave the model on mps
    # move the calibrated weights into a clean fp32 model (drops llmcompressor wrappers/scale params)
    if True:
        sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items() if 'scale' not in k and 'zero_point' not in k and 'g_idx' not in k}
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        ref_sd = model.state_dict()
        info['awq_smoothed_tensors'] = sum(1 for k, v in sd.items() if k in ref_sd and not torch.equal(v, ref_sd[k]))
        model.load_state_dict({k: v for k, v in sd.items() if k in ref_sd}, strict=False)
        if variant == 'awq_g64':  # AWQ modifier only smooths weights; apply g64 RTN to the smoothed weights
            with torch.no_grad():
                for n, m in model.named_modules():
                    if n in names:
                        m.weight.copy_(q_int4_g64(m.weight.float()))
        else:  # gptq: weights must already be on the 4-bit grid
            w = next(m for n, m in model.named_modules() if n in names).weight.detach().reshape(-1, GROUP)[0]
            info['gptq_grid_levels'] = int(w.unique().numel())
    return model, nq, nq // GROUP * 16, 4, info


def bits_per_weight(model, nq, scale_bits, wbits, variant):
    # compressed-tensors wrappers may add parameters (scales); count only original tensors via unique data ptrs
    seen, total = set(), 0
    for n, p in model.named_parameters():
        if 'weight_scale' in n or 'weight_zero_point' in n or 'weight_g_idx' in n:
            continue
        if id(p) in seen:
            continue
        seen.add(id(p)); total += p.numel()
    other = 16 * (total - nq)
    return {'params_M': round(total / 1e6, 2), 'quant_weights_M': round(nq / 1e6, 2),
            'bpw_linear': round((nq * wbits + scale_bits) / nq, 4) if nq else None,
            'bpw_total': round((nq * wbits + scale_bits + (other if nq else total * wbits)) / total, 4)}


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
            s.update(gen_items=len(g), gen_match=mean([r['gen_match'] for r in g]), gen_prefix=mean([r['gen_prefix'] for r in g]))
    smp = next((r for r in rows if 'gen' in r), None)
    s['sample'] = smp['gen'] if smp else None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', action='append', required=True, help='NAME=PATH')
    ap.add_argument('--variants', default=','.join(ALL)); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--gen-limit', type=int, default=8); ap.add_argument('--cap', type=int, default=48)
    ap.add_argument('--calib', type=int, default=128); ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--quant-head', action='store_true')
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
            model, nq, sbits, wbits, info = build(path, v, a.quant_head, calib)
            bpw = bits_per_weight(model, nq, sbits, wbits, v)
            t1 = time.time()
            rows, lps, ntok, kl_s, ag_s = run(model, tok, items, a.cap, stops, a.gen_limit, ref)
            if v == 'fp32':
                ref = {'lp': lps, 'gen': [r.get('gen_ids', []) for r in rows]}
            s = summarize(rows, ntok, kl_s, ag_s, v == 'fp32')
            s.update(bpw, info=info, build_s=round(t1 - t0), eval_s=round(time.time() - t1), cap=a.cap, quant_head=a.quant_head)
            summ[v] = s
            (a.out / f'{name}.{v}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            sfile.write_text(json.dumps(summ, indent=1))
            print(name, v, {k: s[k] for k in s if k != 'sample'}, flush=True)
            del model


if __name__ == '__main__':
    main()
