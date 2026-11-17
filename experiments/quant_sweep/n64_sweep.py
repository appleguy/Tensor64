#!/usr/bin/env python3
"""Monad quantization under N64-exact numerics (b-5fbif.8). Host CPU only.

  n64_sweep.py --sets DIR --out DIR --variants SPEC[;SPEC...] [--limit N] [--pc PC_STUDY_JSONL]
  n64_sweep.py --sets DIR --out DIR --sens FMT [--sens-items N]        # per-block / per-type sensitivity
SPEC = comma list of key=value: fmt (rsp_numerics.FORMATS key or 'fp32'), q (rtn|gptq), mac (float|exact|acc32|vd16),
act (q15|q13), pos (lane position override), hr (activation headroom bits; 'cal' = calibrate per layer),
kv (rsp_numerics.KV_FORMATS key), head (format of the tied embedding/LM head), plan (JSON file {"layer.type": fmt}),
name (label). mac=float = dequantized weights in FP32 (format quality only, no RSP arithmetic).
Metrics: heldout200 teacher-forced answer bpb, token KL(FP32||variant), top-1 agreement (as quant_sweep.py), and the
PC study's 30 publisher prompts (b-5fbif.2 file, template mode, context 64 = prompt + greedy continuation) token
agreement vs FP32. GPTQ Hessians come from panel391 items that are not in heldout200.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / 'g2b_sft_design/retro_run/review'))
import rsp_numerics as R  # noqa: E402
import tick_plan_price as T  # noqa: E402
from tiny_published_score import load, prompt_ids  # noqa: E402

MODEL = 'PleIAs/Monad'
TYPES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
KV = {'fmt': 'fp32'}


def kvq_attention(module, query, key, value, attention_mask, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if KV['fmt'] != 'fp32':
        key = R.kv_fake_quant(key, KV['fmt'], 'k')
        value = R.kv_fake_quant(value, KV['fmt'], 'v')
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


def load_model():
    from transformers import AttentionInterface, AutoModelForCausalLM
    AttentionInterface.register('kvq', kvq_attention)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='kvq').eval()
    return m


def parse(spec: str) -> dict:
    d = dict(fmt='fp32', q='gptq', mac='exact', act='q15', pos=None, hr='0', kv='fp32', head=None, plan=None, name=None)
    for kv in filter(None, spec.split(',')):
        k, v = kv.split('=', 1)
        d[k] = v
    if d['pos'] is not None:
        d['pos'] = int(d['pos'])
    d['head'] = d['head'] or ('fp32' if d['fmt'] == 'fp32' else 'w8_lpv_row')
    if d['name'] is None:
        d['name'] = spec.replace('=', '-').replace(',', '_')
    return d


def linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith('lm_head')]


@torch.no_grad()
def hessians(model, calib, path: Path) -> dict:
    if path.exists():
        return torch.load(path)
    hs, cnt, hooks = {}, {}, []
    lins = linears(model) + [('lm_head', model.lm_head)]
    for n, m in lins:
        def hook(mod, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1]).double()
            hs[n] = hs.get(n, 0) + x.T @ x
            cnt[n] = cnt.get(n, 0) + x.shape[0]
        hooks.append(m.register_forward_hook(hook))
    for ids in calib:
        model(torch.tensor([ids]))
    for h in hooks:
        h.remove()
    hs = {n: (h / cnt[n]).float() for n, h in hs.items()}
    torch.save(hs, path)
    return hs


def fmt_for(d: dict, plan: dict | None, name: str) -> str:
    if plan is not None:
        layer, typ = name.split('.')[2], name.split('.')[-1]
        return plan.get(f'{layer}.{typ}', plan.get(typ, plan.get('default', d['fmt'])))
    return d['fmt']


_QFILES: dict = {}


def qweight(w, hs, n, f, q, cache: Path):
    if q.startswith('file:') and n != 'lm_head':  # QAT export {name: QWeight}; the head keeps GPTQ
        path = q[5:]
        if path not in _QFILES:
            _QFILES[path] = torch.load(path, weights_only=False)
        qw = _QFILES[path][n]
        assert qw.fmt.name == f, (qw.fmt.name, f)
        return qw
    if q.startswith('file:'):
        q = 'gptq'
    p = cache / f'{f}.{q}.{n}.pt'
    if p.exists():
        return torch.load(p, weights_only=False)
    qw = R.quantize_gptq(w, hs[n].double(), R.FORMATS[f]) if q == 'gptq' else R.quantize_rtn(w, R.FORMATS[f])
    tmp = p.with_suffix(f'.tmp{id(qw)}')
    torch.save(qw, tmp)
    tmp.replace(p)  # atomic: parallel jobs may share the cache
    return qw


@torch.no_grad()
def sgptq(base, d: dict, plan: dict | None, hs: dict, calib: list, cache: Path) -> dict:
    """Block-sequential GPTQ (as llmcompressor's 'sequential' pipeline): block l's Hessians come from calibration
    activations that already passed through the quantized blocks 0..l-1. Head/embedding: one-shot GPTQ first."""
    import hashlib
    tag = d['fmt'] if plan is None else 'plan' + hashlib.md5(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:10]
    p = cache / f"sgptq.{tag}.{d['head']}.{len(calib)}.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    model = copy.deepcopy(base)
    inner = model.model
    if d['head'] != 'fp32':
        hq = qweight(model.lm_head.weight.data, hs, 'lm_head', d['head'], 'gptq', cache)
        model.get_input_embeddings().weight.data = hq.dequant().float().clone()
    xs = [inner.embed_tokens(torch.tensor([ids])) for ids in calib]
    ps = [torch.arange(len(ids)).unsqueeze(0) for ids in calib]
    es = [inner.rotary_emb(x, q) for x, q in zip(xs, ps)]
    qws = {}
    for li, layer in enumerate(inner.layers):
        mods = [(f'model.layers.{li}.{n}', m) for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
        hh, cnt, hooks = {}, {}, []
        for n, m in mods:
            def hook(mod, inp, out, n=n):
                x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                hh[n] = hh.get(n, 0) + x.T @ x
                cnt[n] = cnt.get(n, 0) + x.shape[0]
            hooks.append(m.register_forward_hook(hook))
        for x, q, e in zip(xs, ps, es):
            layer(x, attention_mask=None, position_ids=q, position_embeddings=e)
        for h in hooks:
            h.remove()
        for n, m in mods:
            f = fmt_for(d, plan, n)
            if f == 'fp32':
                continue
            qw = R.quantize_gptq(m.weight.data, hh[n] / cnt[n], R.FORMATS[f])
            m.weight.data = qw.dequant().float()
            qws[n] = qw
        outs = []
        for x, q, e in zip(xs, ps, es):
            o = layer(x, attention_mask=None, position_ids=q, position_embeddings=e)
            outs.append(o[0] if isinstance(o, tuple) else o)
        xs = outs
    tmp = p.with_suffix(f'.tmp{id(qws)}')
    torch.save(qws, tmp)
    tmp.replace(p)
    return qws


def build(base, d: dict, hs: dict, cache: Path, calib_ids=None, calib_full=None):
    model = copy.deepcopy(base)
    info = {'formats': {}}
    if d['fmt'] == 'fp32' and d['plan'] is None:
        return model, info
    plan = json.loads(Path(d['plan']).read_text()) if d['plan'] else None
    c = None if d['mac'] == 'float' else R.Contract(32767 if d['act'] == 'q15' else 8191, d['mac'], d['pos'],
                                                     None if d['hr'] == 'cal' else int(d['hr']))
    mods = []
    sq = sgptq(base, d, plan, hs, calib_full, cache) if d['q'] == 'sgptq' else None
    for n, m in linears(model):
        f = fmt_for(d, plan, n)
        info['formats'][f] = info['formats'].get(f, 0) + 1
        if f == 'fp32':
            continue
        qw = sq[n] if sq is not None else qweight(m.weight.data, hs, n, f, d['q'], cache)
        r = R.RSPLinear(m, qw, c)
        parent = model.get_submodule(n.rsplit('.', 1)[0])
        setattr(parent, n.rsplit('.', 1)[1], r)
        mods.append(r)
    if d['head'] != 'fp32':
        qw = qweight(model.lm_head.weight.data, hs, 'lm_head', d['head'], 'gptq' if d['q'] == 'sgptq' else d['q'], cache)
        r = R.RSPLinear(model.lm_head, qw, c)
        model.get_input_embeddings().weight.data = qw.dequant().float().clone()  # tied: same stored matrix
        model.lm_head = r
        mods.append(r)
    if c is not None and c.headroom is None:
        for r in mods:
            r.calibrating = True
        with torch.no_grad():
            for ids in calib_ids:
                model(torch.tensor([ids]))
        for r in mods:
            r.calibrating = False
            r.set_headroom_from_peak()
        info['headroom_hist'] = {}
        for r in mods:
            info['headroom_hist'][str(r.headroom)] = info['headroom_hist'].get(str(r.headroom), 0) + 1
    model._rsp_mods = mods
    return model, info


def pc_prompts(tok, path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        if r['variant'] != 'fp32' or r['mode'] != 'template':
            continue
        s = f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ids = tok(s, add_special_tokens=False)['input_ids']
        assert len(ids) == r['prompt_len'], (r['prompt'], len(ids), r['prompt_len'])
        out.append({'i': r['i'], 'prompt': r['prompt'], 'ids': ids, 'pc_fp32_gen': r['gen_ids']})
    return out


@torch.no_grad()
def evaluate(model, tok, items, prompts, ref=None, ctx=64):
    rows, lps = [], []
    kl_s = ag_s = ntok = 0
    for i, it in enumerate(items):
        p = prompt_ids(tok, it['question'])
        a = tok(' ' + it['answer'], add_special_tokens=False)['input_ids']
        lg = model(torch.tensor([p + a])).logits[0, len(p) - 1:len(p) - 1 + len(a)].float()
        lp = torch.log_softmax(lg, -1)
        nats = -lp[torch.arange(len(a)), torch.tensor(a)].sum().item()
        r = {'id': it['id'], 'src': it['src'], 'n': len(a), 'nats': nats, 'bpb': nats / math.log(2) / len(it['answer'].encode('utf8'))}
        if ref is not None:
            rl = ref['lp'][i]
            kl = (rl.exp() * (rl - lp)).sum(-1)
            r['kl'] = kl.mean().item()
            kl_s += kl.sum().item(); ag_s += (rl.argmax(-1) == lp.argmax(-1)).sum().item(); ntok += len(a)
        else:
            lps.append(lp)
        rows.append(r)
    gens = []
    stop = tok.convert_tokens_to_ids('<|im_end|>')
    for j, pr in enumerate(prompts):
        out = model.generate(torch.tensor([pr['ids']]), max_new_tokens=ctx - len(pr['ids']), do_sample=False,
                             eos_token_id=stop, pad_token_id=stop)[0, len(pr['ids']):].tolist()
        g = {'i': pr['i'], 'gen_ids': out, 'text': tok.decode(out, skip_special_tokens=True)}
        if ref is not None:
            ro = ref['gen'][j]
            m = min(len(out), len(ro))
            g['match'] = sum(x == y for x, y in zip(out, ro)) / max(1, max(len(out), len(ro)))
            g['prefix'] = next((k for k in range(m) if out[k] != ro[k]), m)
            g['exact'] = out == ro
        else:
            g['pc_study_fp32_identical'] = out == pr['pc_fp32_gen']
        gens.append(g)
    return rows, lps, gens, (ntok, kl_s, ag_s)


def summarize(rows, gens, acc, ref_run):
    ntok, kl_s, ag_s = acc
    s = {'items': len(rows), 'tokens': sum(r['n'] for r in rows), 'bpb': sum(r['bpb'] for r in rows) / len(rows),
         'loss_nats_tok': sum(r['nats'] for r in rows) / sum(r['n'] for r in rows)}
    if not ref_run:
        s.update(kl=kl_s / ntok, top1=ag_s / ntok, pc_match=sum(g['match'] for g in gens) / max(1, len(gens)),
                 pc_prefix=sum(g['prefix'] for g in gens) / max(1, len(gens)), pc_exact=sum(g['exact'] for g in gens),
                 pc_items=len(gens))
    else:
        s['pc_study_fp32_identical'] = sum(g['pc_study_fp32_identical'] for g in gens)
    s['sample'] = gens[1]['text'] if len(gens) > 1 else None
    return s


def tick_for(d: dict) -> dict | None:
    if d['plan']:
        plan = {}
        for k, v in json.loads(Path(d['plan']).read_text()).items():
            if '.' in k:
                li, typ = k.split('.')
                plan[(int(li), typ)] = v
            else:
                plan[k] = v
        plan.setdefault('default', d['fmt'] if d['fmt'] in T.PRICE else 'w4_g32')
    else:
        plan = {'default': d['fmt']}
    if plan['default'] not in T.PRICE or d['head'] not in T.PRICE:
        return None
    kv = d['kv'] if d['kv'] != 'fp32' else 'fp16'
    r = T.plan_cost(plan, head=d['head'], kv=kv)
    return {k: r[k] for k in ('bpw', 'pi_ms', 'sp_ms', 'rsp_ms', 'attention_ms', 'token_ms', 'bound', 'kv')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variants', default=''); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--pc', type=Path, default=Path('/Volumes/NVM/Tensor64-Private/results/pc-study/monad.jsonl'))
    ap.add_argument('--pc-limit', type=int, default=30); ap.add_argument('--calib', type=int, default=128)
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--tag', default='main')
    ap.add_argument('--sens', default=''); ap.add_argument('--sens-items', type=int, default=48)
    ap.add_argument('--sens-base', default='w4_g32'); ap.add_argument('--sens-group', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    fixed = load(a.sets / 'fixed95.jsonl'); panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = [r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')]
    fx = {r['id']: r for r in fixed}
    items = [fx[i] if i in fx else {**panel[i], 'src': 'panel391'} for i in held]
    assert len(items) == 200
    if a.limit:  # interleave sources so a prefix keeps the fixed95/panel mix
        f95 = [x for x in items if x['src'] == 'fixed95']; pnl = [x for x in items if x['src'] != 'fixed95']
        items = [x for pair in zip(f95, pnl) for x in pair][:a.limit]
    hs_ids = set(held)
    calib = [(prompt_ids(tok, r['question']) + tok(' ' + r['answer'], add_special_tokens=False)['input_ids'])[:512]
             for k, r in panel.items() if k not in hs_ids][:a.calib]
    prompts = pc_prompts(tok, a.pc)[:a.pc_limit]
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / 'qcache'; cache.mkdir(exist_ok=True)
    base = load_model()
    hs = hessians(base, calib, a.out / 'hessians.pt')
    reff = a.out / f'ref_fp32_{len(items)}_{len(prompts)}.pt'
    if reff.exists():
        ref = torch.load(reff)
    else:
        KV['fmt'] = 'fp32'
        rows, lps, gens, acc = evaluate(base, tok, items, prompts)
        ref = {'lp': lps, 'gen': [g['gen_ids'] for g in gens], 'summary': summarize(rows, gens, acc, True)}
        torch.save(ref, reff)
        (a.out / 'fp32.gens.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in gens))
        print('fp32', ref['summary'], flush=True)
    sfile = a.out / f'summary.{a.tag}.json'
    summ = json.loads(sfile.read_text()) if sfile.exists() else {'fp32': ref['summary']}
    if a.sens:
        return sensitivity(a, base, tok, items[:a.sens_items], hs, cache, ref, summ, sfile)
    for spec in filter(None, a.variants.split(';')):
        d = parse(spec)
        if d['name'] in summ and summ[d['name']].get('items') == len(items):
            continue
        t0 = time.time()
        KV['fmt'] = d['kv']
        model, info = build(base, d, hs, cache, calib[:16], calib)
        t1 = time.time()
        rows, _, gens, acc = evaluate(model, tok, items, prompts, ref)
        s = summarize(rows, gens, acc, False)
        mods = getattr(model, '_rsp_mods', [])
        sat = sum(m.stats.get('sat', 0) for m in mods); tot = sum(m.stats.get('n', 0) for m in mods)
        s.update(spec=d, info=info, sat_partials=sat, partials=tot, sat_frac=sat / tot if tot else 0.0,
                 tick=tick_for(d), build_s=round(t1 - t0), eval_s=round(time.time() - t1))
        summ[d['name']] = s
        (a.out / f"{d['name']}.gens.jsonl").write_text(''.join(json.dumps(g) + '\n' for g in gens))
        sfile.write_text(json.dumps(summ, indent=1))
        print(d['name'], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                                     if k in ('bpb', 'kl', 'top1', 'pc_match', 'pc_exact', 'sat_frac', 'eval_s')}),
              s['tick'] and s['tick']['token_ms'], flush=True)
        del model


@torch.no_grad()
def sensitivity(a, base, tok, items, hs, cache, ref, summ, sfile):
    """Swap one block (all 7 matrices) or one matrix type (all 64 layers) from the base format to a.sens; rest base.
    Weights are dequantized GPTQ codes in FP32 (mac=float): format sensitivity, not arithmetic."""
    sub_ref = {'lp': ref['lp'][:len(items)], 'gen': []}
    G = a.sens_group
    out = a.out / (f'sens.{a.sens}.on.{a.sens_base}.json' if G == 1 else f'sens.{a.sens}.on.{a.sens_base}.g{G}.n{len(items)}.json')
    res = json.loads(out.read_text()) if out.exists() else {}
    keys = ['base'] + ([f'block{li}' for li in range(64)] if G == 1 else [f'grp{li}' for li in range(0, 64, G)]) + [f'type:{t}' for t in TYPES]
    for key in keys:
        if key in res:
            continue
        plan = {'default': a.sens_base}
        if key.startswith('block'):
            li = int(key[5:])
            plan.update({f'{li}.{t}': a.sens for t in TYPES})
        elif key.startswith('grp'):
            g0 = int(key[3:])
            plan.update({f'{li}.{t}': a.sens for li in range(g0, g0 + G) for t in TYPES})
        elif key.startswith('type:'):
            plan[key[5:]] = a.sens
        pf = cache / f'plan_{a.sens}_{key.replace(":", "_")}.json'
        pf.write_text(json.dumps(plan))
        d = parse(f'fmt={a.sens_base},mac=float,plan={pf},name=s')
        model, _ = build(base, d, hs, cache)
        rows, _, _, acc = evaluate(model, tok, items, [], sub_ref)
        ntok, kl_s, ag_s = acc
        res[key] = {'kl': kl_s / ntok, 'top1': ag_s / ntok, 'bpb': sum(r['bpb'] for r in rows) / len(rows)}
        out.write_text(json.dumps(res, indent=1))
        print(a.sens, key, res[key], flush=True)
        del model


if __name__ == '__main__':
    main()
