#!/usr/bin/env python3
"""Falcon-H1-Tiny-90M-Instruct quantization under N64-exact numerics (b-5fbif.11). Host CPU only.

  falcon_n64.py --sets DIR --out DIR --variants SPEC[;SPEC...] [--limit 100] [--calib 64]
  falcon_n64.py --sets DIR --out DIR --sens FMT [--sens-items 24] [--sens-base w4_g64]

SPEC = comma list of key=value:
  fmt   rsp_numerics.FORMATS key, or fp32
  q     rtn | gptq | file:PATH      (file: QAT export from falcon_qat.py, per-linear QWeight incl. its format)
  mac   float | exact | acc32 | vd16 (float = dequantized weights in FP32, format quality only)
  act   q15 | q13;  pos = lane position override;  hr = activation headroom bits or 'cal'
  kv    rsp_numerics.KV_FORMATS key, stored after RoPE
  head  format of the tied lm_head/embedding matrix
  plan  JSON file {"layer.type": fmt}
  conv  fp32 | q8      depthwise Mamba conv1d (4 taps), Q15 acts x int8 codes, fp16 scale/channel
  ssm   fp32 | s16 | s8  recurrent SSM state, conv_state and dt stored precision (per vector scale). Not fp32 =>
        token-by-token decode with a cache (scoring and generation): chunked prefill never stores state per token
  step  0 | 1  force the token-by-token cache path with ssm=fp32 (path sanity check)
  mdt   fp32 | fp16    A_log / D / dt_bias storage
  name  label

Falcon-H1 hybrid block: attention (q/k/v/o) and Mamba2 (in_proj 1688x512 = z|x|dt|B|C, conv1d,
A_log/D/dt_bias, SSM state, gate z, out_proj) run in parallel on the residual; then the gated
MLP (gate/up/down 768). muP multipliers (embedding 0.11083984375 = 227*2^-11, lm_head 0.078125 =
5*2^-6, ssm/attn multipliers 1.0) are exactly representable in fp16, so they are applied in fp32.
Metrics: heldout n=100 teacher-forced bpb, token KL(fp32||variant), top-1, and the 30 PC-study
Falcon prompts at ctx 64 greedy vs the pc-study fp32 generations
(/Volumes/NVM/Tensor64-Private/results/pc-study/falcon.jsonl). GPTQ Hessians come from panel391
items not in the eval set. Tick price: tick_falcon.plan_cost (SIM-TICK).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'g2b_sft_design/retro_run/review'))
import rsp_numerics as R  # noqa: E402
import tick_falcon as T  # noqa: E402
from tiny_published_score import load, prompt_ids  # noqa: E402

MODEL = ('/Volumes/NVM/models/huggingface/hub/models--tiiuae--Falcon-H1-Tiny-90M-Instruct/'
         'snapshots/e6389502a0b12cd8da894b395ba5bf7436873b16')
PC = Path(os.environ.get('FALCON_PC', '/Volumes/NVM/Tensor64-Private/results/pc-study/falcon.jsonl'))
TYPES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj', 'out_proj',
         'gate_proj', 'up_proj', 'down_proj']
BLOCKS = 24
KV = {'fmt': 'fp32'}
CONV = {'fmt': 'fp32'}
SSM = {'fmt': 'fp32'}

# ---------- depthwise conv1d: exact shift-multiply-add (kv_agreement patch, ~70x faster on CPU)
# and optional N64 emulation: Q15 activations per position vector x int8 codes, fp16 scale per channel.
_orig_conv1d = F.conv1d


def _dwconv1d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if (groups > 1 and groups == x.shape[1] and weight.shape[1] == 1 and stride == 1
            and dilation == 1 and isinstance(padding, int)):
        k = weight.shape[-1]
        if padding:
            x = F.pad(x, (padding, padding))
        n = x.shape[-1] - k + 1
        if CONV['fmt'] in ('fp32', 'w8'):  # activations exact; conv weights are quantized in place by _quant_mamba_aux
            out = sum(x[..., j:j + n] * weight[:, 0, j:j + 1] for j in range(k))
        else:
            B, C, L = x.shape
            q15 = 32767
            flat = x.transpose(1, 2).reshape(-1, C).float()  # per-position vector: one Q15 scale
            s = flat.abs().amax(1).clamp_min(R.SCALE_FLOOR) / q15
            codes = torch.round(flat / s[:, None]).clamp(-q15, q15).reshape(B, L, C).transpose(1, 2)
            wq = weight[:, 0, :]
            ws = (wq.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -20) / 127).half().float().clamp_min(R.SCALE_FLOOR)
            wc = torch.round(wq / ws).clamp(-127, 127).double()
            sp = s.reshape(B, L)  # one Q15 scale per input position vector; each tap carries its own
            out = sum(codes[..., j:j + n] * wc[:, j:j + 1] * sp[:, j:j + n].reshape(B, 1, n) for j in range(k))
            out = out * ws.reshape(1, C, 1)
        out = out.float()
        return out + bias[:, None] if bias is not None else out
    return _orig_conv1d(x, weight, bias, stride, padding, dilation, groups)


F.conv1d = _dwconv1d


def kvq_attention(module, query, key, value, attention_mask, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if KV['fmt'] != 'fp32':  # K after RoPE + key_multiplier, V from v_proj: cache-store time
        key = R.kv_fake_quant(key, KV['fmt'], 'k')
        value = R.kv_fake_quant(value, KV['fmt'], 'v')
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


def load_model():
    from transformers import AttentionInterface, AutoModelForCausalLM
    AttentionInterface.register('kvq', kvq_attention)
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                attn_implementation='kvq').eval()


def parse(spec: str) -> dict:
    d = dict(fmt='fp32', q='gptq', mac='exact', act='q15', pos=None, hr='cal', kv='fp32', head=None,
             plan=None, name=None, conv='fp32', ssm='fp32', mdt='fp32', ol=0.0, had='0', step='0')
    for kv in filter(None, spec.split(',')):
        k, v = kv.split('=', 1)
        d[k] = v
    if d['pos'] is not None:
        d['pos'] = int(d['pos'])
    d['ol'] = float(d['ol'])
    d['head'] = d['head'] or ('fp32' if d['fmt'] == 'fp32' else 'w8_lpv_row')
    if d['name'] is None:
        d['name'] = spec.replace('=', '-').replace(',', '_')
    return d


def linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n != 'lm_head']


def fmt_for(d: dict, plan: dict | None, name: str) -> str:
    if plan is not None:
        layer, typ = name.split('.')[2], name.split('.')[-1]
        return plan.get(f'{layer}.{typ}', plan.get(typ, plan.get('default', d['fmt'])))
    return d['fmt']


@torch.no_grad()
def hessians(model, calib, path: Path) -> dict:
    if path.exists():
        return torch.load(path)
    hs, cnt, hooks = {}, {}, []
    for n, m in linears(model) + [('lm_head', model.lm_head)]:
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


_QFILES: dict = {}


def qweight(w, hs, n, f, q, cache: Path):
    if q.startswith('file:'):  # QAT export {linear name: QWeight}; the lm_head falls through to GPTQ
        qf = _QFILES.setdefault(q, torch.load(q[5:], weights_only=False))
        if n in qf:
            return qf[n]
        q = 'gptq'
    p = cache / f'{f}.{q}.{n}.pt'
    if p.exists():
        return torch.load(p, weights_only=False)
    qw = R.quantize_gptq(w, hs[n].double(), R.FORMATS[f]) if q == 'gptq' else R.quantize_rtn(w, R.FORMATS[f])
    tmp = p.with_suffix(f'.tmp{id(qw)}')
    torch.save(qw, tmp)
    tmp.replace(p)
    return qw


def outlier_rows(w: torch.Tensor, f: str, q: str, hs: dict, n: str, cache: Path, factor: float,
                 w8: str = 'w8_g32'):
    """Output rows whose absmax > factor x the median row absmax stay at w8; the rest use f.
    Falcon mamba.in_proj carries the model's outlier rows; W4 without this is unusable."""
    rowmax = w.abs().amax(1)
    sel = rowmax > factor * rowmax.median()
    if int(sel.sum()) == 0 or int(sel.sum()) == w.shape[0]:
        return None, sel
    p = cache / f'{f}.{q}.ol{factor:g}.{n}.pt'
    if p.exists():
        return torch.load(p, weights_only=False), sel
    key = f'{n}.ol{factor:g}'
    qw = qweight(w[sel], {key: hs[n]}, key, w8, q, cache)
    tmp = p.with_suffix(f'.tmp{id(qw)}')
    torch.save(qw, tmp)
    tmp.replace(p)
    return qw, sel


class RSPMixedRows(torch.nn.Module):
    """One matrix stored as f everywhere except outlier output rows at w8: two N64 GEMV passes,
    only the selected rows of the second are kept. Same Contract/headroom handling as RSPLinear."""

    def __init__(self, lin: torch.nn.Linear, qw: R.QWeight, qw8: R.QWeight, sel: torch.Tensor,
                 c: R.Contract | None):
        super().__init__()
        self.qw, self.qw8, self.sel, self.c = qw, qw8, sel, c
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.wdq = qw.dequant().float()
        self.wdq[sel] = qw8.dequant().float()
        self.headroom = 0 if c is None or c.headroom is None else c.headroom
        self.calibrating = False
        self.peak = 0.0
        self.stats: dict = {}

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        if self.c is None:
            return torch.nn.functional.linear(x, self.wdq)
        if self.calibrating:
            c0 = R.Contract(self.c.act_qmax, 'acc32', self.c.pos, 0, self.c.scale_path)
            s4, s8 = {}, {}
            y = R.rsp_gemv(x2, self.qw, c0, 0, s4)
            y8 = R.rsp_gemv(x2, self.qw8, c0, 0, s8)
            self.peak = max(self.peak, s4.get('maxdot', 0.0), s8.get('maxdot', 0.0))
            y = y.clone()
            y[:, self.sel] = y8
            return y.reshape(*shp[:-1], self.out_features)
        y = R.rsp_gemv(x2, self.qw, self.c, self.headroom, self.stats)
        y8 = R.rsp_gemv(x2, self.qw8, self.c, self.headroom, self.stats)
        y = y.clone()
        y[:, self.sel] = y8
        return y.reshape(*shp[:-1], self.out_features)

    def set_headroom_from_peak(self, margin_bits: int = 0):
        if self.c is None or self.c.headroom is not None:
            return
        limit = 2.0 ** 31 - 1 if self.c.mac == 'exact' else (2.0 ** 30 - 2.0 ** 15 if self.c.mac == 'vd16' else 2.0 ** 46)
        self.headroom = (max(0, math.ceil(math.log2(self.peak / limit))) if self.peak > limit else 0) + margin_bits


def _had_bs(n: int) -> tuple[int, int]:
    bs = 1
    while n % (bs * 2) == 0:
        bs *= 2
    return bs, n // bs


def _had_mat(bs: int) -> torch.Tensor:
    H = torch.tensor([[1.0]])
    while H.shape[0] < bs:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(bs)


def _rot_w(w: torch.Tensor, H: torch.Tensor, nb: int, n: int) -> torch.Tensor:
    """W' : columns rotated inside each bs-block, W'[o, block] = H @ W[o, block] (H orthogonal)."""
    return torch.einsum('ij,onj->oni', H.double(), w.double().reshape(w.shape[0], nb, H.shape[0])).reshape(w.shape[0], n).float()


class RSPHad(R.RSPLinear):
    """RSPLinear whose input columns were rotated by a normalized block-Hadamard before quantization.
    Input side only: y = x H (W H)^T = x W^T exactly, so the format error moves off the outlier
    columns with no output inverse. RSP cost = log2(bs) add/sub passes over the input vector
    (O(K log2 bs) scalar adds vs K*N MACs): 512*9/8 / 62.5 MHz = 9.2 us per body matrix per token."""

    def __init__(self, lin, qw, c, H: torch.Tensor):
        super().__init__(lin, qw, c)
        self.bs = H.shape[0]
        self.H = H.float()

    def _rot(self, x2):
        nb = x2.shape[-1] // self.bs
        H = self.H.to(x2.dtype)
        return torch.einsum('ij,rnj->rni', H, x2.reshape(x2.shape[0], nb, self.bs)).reshape(x2.shape[0], -1)

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        x2 = self._rot(x2)
        if self.c is None:
            return torch.nn.functional.linear(x2, self.wdq).reshape(*shp[:-1], self.out_features)
        if self.calibrating:
            st: dict = {}
            y = R.rsp_gemv(x2, self.qw, R.Contract(self.c.act_qmax, 'acc32', self.c.pos, 0, self.c.scale_path), 0, st)
            self.peak = max(self.peak, st['maxdot'])
        else:
            y = R.rsp_gemv(x2, self.qw, self.c, self.headroom, self.stats)
        return y.reshape(*shp[:-1], self.out_features)


def _quant_state(t: torch.Tensor, fmt: str) -> torch.Tensor:
    """Per (last-dim) vector symmetric code with a floored base: recurrent state [B,H,d_head,d_state]
    gets one scale per head-state vector, conv state [B, C, 3] one per channel."""
    bits = {'s16': 16, 's8': 8}[fmt]
    q = 2 ** (bits - 1) - 1
    x = t.reshape(-1, t.shape[-1]).float()
    s = (x.abs().amax(1, keepdim=True).clamp_min(R.SCALE_FLOOR) / q)
    return (torch.round(x / s).clamp(-q, q) * s).reshape(t.shape).to(t.dtype)



def _quant_dt(dt: torch.Tensor, fmt: str) -> torch.Tensor:
    """Per-token dt vector over heads (last dim) held at s16/s8 after softplus, one scale per vector."""
    return _quant_state(dt, fmt)


def _patch_mamba_fns():
    """dt (post bias+softplus) and the stored recurrent state are quantized inside the Mamba2 update, so the
    readout y = C.state sees the stored (quantized) state. Chunk path (first token) quantizes dt only."""
    import transformers.models.falcon_h1.modeling_falcon_h1 as FH
    if getattr(FH, '_t64_patched', False):
        return
    orig_chunk = FH.mamba2_chunk_scan

    def update(state, hidden_states, dt, A, B, C, D=None, dt_bias=None, dt_softplus=False, z=None, **kw):
        if SSM['fmt'] == 'fp32':
            return _orig_update(state, hidden_states, dt, A, B, C, D, dt_bias, dt_softplus, z, **kw)
        bsz, nh, hd = hidden_states.shape
        ng, ds = B.shape[1], B.shape[-1]
        if dt_bias is not None:
            dt = dt + dt_bias.to(dt.dtype)
        if dt_softplus:
            dt = F.softplus(dt)
        dt = _quant_dt(dt[..., :1].squeeze(-1), SSM['fmt'])[..., None].expand(-1, -1, hd)[..., None]  # [B,H,hd,1]
        dA = torch.exp(dt.float() * A.float())
        Bm = B.reshape(bsz, ng, 1, ds).expand(bsz, ng, nh // ng, ds).reshape(bsz, nh, 1, ds)
        new = state * dA + dt * Bm * hidden_states[..., None]
        state.copy_(_quant_state(new, SSM['fmt']).to(state.dtype))
        SSM['upd'] = SSM.get('upd', 0) + 1
        Cm = C.reshape(bsz, ng, 1, ds).expand(bsz, ng, nh // ng, ds).reshape(bsz * nh, ds, 1)
        out = torch.bmm(state.to(Cm.dtype).reshape(bsz * nh, hd, ds), Cm).reshape(bsz, nh, hd)
        if D is not None:
            out = out + hidden_states * D
        if z is not None:
            out = out * F.silu(z)
        return out.to(hidden_states.dtype)

    def chunk(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None, dt_softplus=False,
              dt_limit=(0.0, float('inf')), return_final_states=False, **kw):
        if SSM['fmt'] != 'fp32':
            if dt_bias is not None:
                dt = dt + dt_bias.to(dt.dtype)
            if dt_softplus:
                dt = F.softplus(dt)
            dt, dt_bias, dt_softplus = _quant_dt(dt, SSM['fmt']), None, False
            SSM['chunk'] = SSM.get('chunk', 0) + 1
        return orig_chunk(hidden_states, dt, A, B, C, chunk_size, D=D, dt_bias=dt_bias, initial_states=initial_states,
                          dt_softplus=dt_softplus, dt_limit=dt_limit, return_final_states=return_final_states, **kw)

    _orig_update = FH.mamba2_selective_state_update
    FH.mamba2_selective_state_update = update
    FH.mamba2_chunk_scan = chunk
    FH._t64_patched = True


@torch.no_grad()
def _step_logits(model, ids):
    """Logits after each token of ids, one token per forward with the hybrid cache (console decode path)."""
    cache, out = None, []
    for t in ids:
        o = model(torch.tensor([[t]]), past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        out.append(o.logits[0, -1].float())
    return torch.stack(out)


def score_logits_step(model, p, a, ctx=64):
    """Same windows as score_logits (each position sees ids[max(0,pos-62):pos+1]) but decoded token by token.
    All positions whose window starts at 0 share one pass; later windows each get their own."""
    ids = p + a
    pos_all = list(range(len(p) - 1, len(p) - 1 + len(a)))
    lo = ctx - 2
    first = [q for q in pos_all if q <= lo]
    res = {}
    if first:
        lg = _step_logits(model, ids[:max(first) + 1])
        for q in first:
            res[q] = lg[q]
    for q in pos_all:
        if q > lo:
            res[q] = _step_logits(model, ids[q - lo:q + 1])[-1]
    return torch.stack([res[q] for q in pos_all])


@torch.no_grad()
def generate_step(model, ids, stops, ctx):
    ids = ids[-(ctx - 1):]
    n_new = min(36, ctx - len(ids))
    cache, lg = None, None
    for t in ids:
        o = model(torch.tensor([[t]]), past_key_values=cache, use_cache=True)
        cache, lg = o.past_key_values, o.logits[0, -1]
    out = []
    for _ in range(n_new):
        nxt = int(lg.argmax())
        out.append(nxt)
        if nxt in stops:
            break
        o = model(torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
        cache, lg = o.past_key_values, o.logits[0, -1]
    return out


def _wrap_mamba_states(model):
    """Quantize the stored Mamba2 recurrent + conv state right after each mixer update (the console keeps
    them in RDRAM between tokens; per-token decode is the only path where this matters)."""
    for li, layer in enumerate(model.model.layers):
        m = getattr(layer, 'mamba', None)
        if m is None:
            continue
        orig = m.forward

        def wrap(*args, _o=orig, _li=li, **kw):
            out = _o(*args, **kw)
            try:
                cache = kw.get('cache_params')
                if cache is None or not hasattr(cache, 'get_recurrent_state'):
                    cache = next((a for a in list(args) + list(kw.values())
                                  if hasattr(a, 'get_recurrent_state')), None)
                if cache is None:
                    return out
                for getter in ('get_recurrent_state', 'get_conv_state'):
                    fn = getattr(cache, getter, None)
                    if fn is None:
                        continue
                    try:
                        t = fn(_li, state_idx=0)
                    except TypeError:
                        t = fn(_li)
                    if torch.is_tensor(t) and t.numel():
                        t.copy_(_quant_state(t, SSM['fmt']))
                        SSM['n'] = SSM.get('n', 0) + 1
            except Exception as e:  # never break a run over a cache-API mismatch
                SSM['err'] = repr(e)
            return out

        m.forward = wrap


def _quant_mamba_aux(model, d: dict):
    for layer in model.model.layers:
        m = layer.mamba
        if d['mdt'] == 'fp16':
            for name in ('A_log', 'D', 'dt_bias'):
                p = getattr(m, name)
                p.data = p.data.half().float()
        if d['conv'] != 'fp32':
            w = m.conv1d.weight.data  # [C,1,k]
            wq = w[:, 0, :]
            s = (wq.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -20) / 127).half().float().clamp_min(R.SCALE_FLOOR)
            m.conv1d.weight.data = (torch.round(wq / s).clamp(-127, 127) * s).reshape(w.shape)


def build(base, d: dict, hs: dict, cache: Path, calib_ids=None):
    global CONV, SSM
    model = copy.deepcopy(base)
    info = {'formats': {}}
    plan = json.loads(Path(d['plan']).read_text()) if d['plan'] else None
    CONV['fmt'] = d['conv']
    SSM.clear()
    SSM['fmt'] = d['ssm']
    SSM['step'] = d['ssm'] != 'fp32' or d['step'] == '1'
    if SSM['step']:
        _patch_mamba_fns()
    _quant_mamba_aux(model, d)
    if d['fmt'] == 'fp32' and plan is None and d['head'] == 'fp32':
        return model, info
    c = None if d['mac'] == 'float' else R.Contract(32767 if d['act'] == 'q15' else 8191, d['mac'], d['pos'],
                                                     None if d['hr'] == 'cal' else int(d['hr']))
    mods = []
    qbytes = 0.0
    had = d.get('had') == '1'
    info['had'] = had
    for n, m in linears(model):
        f = fmt_for(d, plan, n)
        if d['q'].startswith('file:'):
            f = qweight(m.weight.data, hs, n, f, d['q'], cache).fmt.name
        info['formats'][f] = info['formats'].get(f, 0) + 1
        if f == 'fp32':
            continue
        if had:
            bs, nb = _had_bs(m.in_features)
            H = _had_mat(bs)
            Wr = _rot_w(m.weight.data, H, nb, m.in_features)
            if d['q'] == 'gptq':
                Rm = torch.block_diag(*([H.double()] * nb))
                hs2 = {n + '.had': (Rm.T @ hs[n].double() @ Rm).float()}
                qw = qweight(Wr, hs2, n + '.had', f, 'gptq', cache)
            else:
                qw = R.quantize_rtn(Wr, R.FORMATS[f])
            qbytes += R.FORMATS[f].bpw(m.in_features) * qw.codes.numel() / 8
            r = RSPHad(m, qw, c, H)
            parent = model.get_submodule(n.rsplit('.', 1)[0])
            setattr(parent, n.rsplit('.', 1)[1], r)
            mods.append(r)
            continue
        qw = qweight(m.weight.data, hs, n, f, d['q'], cache)
        qbytes += R.FORMATS[f].bpw(m.in_features) * qw.codes.numel() / 8
        qw8, sel = outlier_rows(m.weight.data, f, d['q'], hs, n, cache, d['ol']) if d['ol'] > 0 else (None, None)
        if qw8 is not None:
            info['outlier_rows'] = info.get('outlier_rows', 0) + int(sel.sum())
            qbytes += R.FORMATS[qw8.fmt.name].bpw(m.in_features) * qw8.codes.numel() / 8
            r = RSPMixedRows(m, qw, qw8, sel, c)
        else:
            r = R.RSPLinear(m, qw, c)
        parent = model.get_submodule(n.rsplit('.', 1)[0])
        setattr(parent, n.rsplit('.', 1)[1], r)
        mods.append(r)
    if d['head'] != 'fp32':
        qw = qweight(model.lm_head.weight.data, hs, 'lm_head', d['head'], d['q'], cache)
        qbytes += R.FORMATS[d['head']].bpw(model.lm_head.in_features) * qw.codes.numel() / 8
        model.get_input_embeddings().weight.data = qw.dequant().float().clone()  # tied
        model.lm_head = R.RSPLinear(model.lm_head, qw, c)
        mods.append(model.lm_head)
    info['quant_bytes'] = int(qbytes)
    if c is not None and c.headroom is None:
        for r in mods:
            r.calibrating = True
        with torch.no_grad():
            for ids in calib_ids or []:
                model(torch.tensor([ids]))
        for r in mods:
            r.calibrating = False
            r.set_headroom_from_peak()
        info['headroom_hist'] = {}
        for r in mods:
            info['headroom_hist'][str(r.headroom)] = info['headroom_hist'].get(str(r.headroom), 0) + 1
    if c is not None:
        mod_ids = {id(r) for r in mods}
        info['headroom_by_module'] = {n: r.headroom for n, r in model.named_modules() if id(r) in mod_ids}
    model._rsp_mods = mods
    if SSM['fmt'] != 'fp32':
        _wrap_mamba_states(model)
    return model, info


def pc_prompts(tok, path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        if r['variant'] != 'fp32' or r['mode'] != 'template':
            continue
        ids = tok.apply_chat_template([{'role': 'user', 'content': r['prompt']}],
                                      add_generation_prompt=True, tokenize=True, return_dict=True)['input_ids']
        assert len(ids) == r['prompt_len'], (r['prompt'], len(ids), r['prompt_len'])
        out.append({'i': r['i'], 'prompt': r['prompt'], 'ids': ids, 'pc_fp32_gen': r['gen_ids']})
    return out


def stops_of(tok):
    return sorted({t for t in (tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>'),
                               tok.convert_tokens_to_ids('<|endoftext|>'))
                   if isinstance(t, int) and t >= 0 and t != tok.unk_token_id})


@torch.no_grad()
def score_logits(model, p, a, ctx=64, full_context=False):
    ids = p + a
    if SSM.get('step') and not full_context:
        return score_logits_step(model, p, a, ctx)
    if full_context:
        return model(torch.tensor([ids])).logits[0, len(p)-1:len(p)-1+len(a)].float()
    # Recompute each sliding window from scratch: truncating attention alone would
    # leave older information in the recurrent Mamba state.
    logits = []
    for pos in range(len(p) - 1, len(p) - 1 + len(a)):
        window = ids[max(0, pos - (ctx - 2)):pos + 1]
        logits.append(model(torch.tensor([window]), use_cache=False).logits[0, -1].float())
    return torch.stack(logits)


def generate_one(model, tok, ids, stops, ctx):
    if SSM.get('step'):
        return generate_step(model, ids, stops, ctx)
    ids = ids[-(ctx - 1):]
    return model.generate(torch.tensor([ids]), max_new_tokens=min(36, ctx - len(ids)),
                          do_sample=False, eos_token_id=stops, pad_token_id=stops[0])[0, len(ids):].tolist()


def compare_gen(out, ro):
    m = min(len(out), len(ro))
    return {'match': sum(x == y for x, y in zip(out, ro)) / max(1, max(len(out), len(ro))),
            'prefix': next((k for k in range(m) if out[k] != ro[k]), m), 'exact': out == ro}


@torch.no_grad()
def evaluate(model, tok, items, prompts, ref=None, ctx=64, full_context=False):
    rows, lps = [], []
    kl_s = ag_s = ntok = 0
    for i, it in enumerate(items):
        p = prompt_ids(tok, it['question'])
        a = tok(it['answer'], add_special_tokens=False)['input_ids'] if getattr(tok, 'chat_template', None) \
            else tok(' ' + it['answer'], add_special_tokens=False)['input_ids']
        lg = score_logits(model, p, a, ctx, full_context)
        lp = torch.log_softmax(lg, -1)
        nats = -lp[torch.arange(len(a)), torch.tensor(a)].sum().item()
        r = {'id': it['id'], 'src': it['src'], 'n': len(a), 'nats': nats,
             'answer_bytes': len(it['answer'].encode('utf8')),
             'bpb': nats / math.log(2) / len(it['answer'].encode('utf8'))}
        if ref is not None:
            rl = ref['lp'][i]
            kl = (rl.exp() * (rl - lp)).sum(-1)
            r['kl'] = kl.mean().item()
            r['kl_sum'] = kl.sum().item()
            r['top1_correct'] = (rl.argmax(-1) == lp.argmax(-1)).sum().item()
            kl_s += r['kl_sum']
            ag_s += r['top1_correct']
            ntok += len(a)
        else:
            lps.append(lp)
        rows.append(r)
        if (i + 1) % 10 == 0:
            print(f'teacher-forced {i + 1}/{len(items)}', flush=True)
    gens, item_gens = [], []
    stops = stops_of(tok)
    for i, it in enumerate(items):
        out = generate_one(model, tok, prompt_ids(tok, it['question']), stops, ctx)
        g = {'id': it['id'], 'gen_ids': out}
        if ref is not None and 'item_gen' in ref:
            g.update(compare_gen(out, ref['item_gen'][i]))
        item_gens.append(g)
    for j, pr in enumerate(prompts):
        out = generate_one(model, tok, pr['ids'], stops, ctx)
        g = {'i': pr['i'], 'gen_ids': out, 'text': tok.decode(out, skip_special_tokens=True)}
        if ref is not None:
            ro = ref['gen'][j]
            g.update(compare_gen(out, ro))
        else:
            g['pc_study_fp32_identical'] = out == pr['pc_fp32_gen']
        gens.append(g)
    return rows, lps, gens, (ntok, kl_s, ag_s), item_gens


def write_item_metrics(out: Path, name: str, rows: list[dict]) -> None:
    """Persist the evaluated rows; cached reference runs do not invent missing rows."""
    (out / f'{name}.items.metrics.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def summarize(rows, gens, acc, ref_run, item_gens=None):
    ntok, kl_s, ag_s = acc
    s = {'items': len(rows), 'tokens': sum(r['n'] for r in rows),
         'bpb': sum(r['bpb'] for r in rows) / len(rows),
         'loss_nats_tok': sum(r['nats'] for r in rows) / sum(r['n'] for r in rows)}
    if not ref_run:
        s.update(kl=kl_s / ntok, top1=ag_s / ntok,
                 pc_match=sum(g['match'] for g in gens) / max(1, len(gens)),
                 pc_prefix=sum(g['prefix'] for g in gens) / max(1, len(gens)),
                 pc_exact=sum(g['exact'] for g in gens), pc_items=len(gens))
    else:
        s['pc_study_fp32_identical'] = sum(g['pc_study_fp32_identical'] for g in gens)
    s['sample'] = gens[1]['text'] if len(gens) > 1 else None
    if item_gens and not ref_run:
        s.update(gen_match=sum(g['match'] for g in item_gens) / len(item_gens),
                 gen_exact=sum(g['exact'] for g in item_gens), gen_items=len(item_gens))
    return s


def tick_for(d: dict) -> dict | None:
    plan = {'default': d['fmt']}
    if d['plan']:
        for k, v in json.loads(Path(d['plan']).read_text()).items():
            if '.' in k:
                li, typ = k.split('.')
                plan[(int(li), typ)] = v
            else:
                plan[k] = v
        plan.setdefault('default', d['fmt'] if d['fmt'] in T.PRICE else 'w4_g64')
    if plan['default'] not in T.PRICE or d['head'] not in T.PRICE:
        return None
    kv = d['kv'] if d['kv'] != 'fp32' else 'fp16'
    r = T.plan_cost(plan, head=d['head'], kv=kv, had=d.get('had') == '1')
    return {k: r[k] for k in ('bpw', 'bytes', 'pi_ms', 'sp_ms', 'rsp_ms', 'attention_ms', 'fixed_ms', 'had_ms',
                              'token_ms', 'token_ms_serial', 'bound', 'kv', 'fits', 'unpriced')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--variants', default='')
    ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--calib', type=int, default=64)
    ap.add_argument('--pc-limit', type=int, default=30)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--sens', default='')
    ap.add_argument('--sens-items', type=int, default=24)
    ap.add_argument('--sens-base', default='w4_g64')
    ap.add_argument('--sens-group', type=int, default=1)
    ap.add_argument('--full-context', action='store_true', help='legacy unbounded teacher-forced scoring')
    ap.add_argument('--reference-kv', default='fp16', choices=R.KV_FORMATS)
    ap.add_argument('--reuse-cache', type=Path, help='existing study directory with Hessians and qcache')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    fixed = load(a.sets / 'fixed95.jsonl')
    panel = {r['id']: r for r in load(a.sets / 'panel391_ids.jsonl')}
    held = [r['id'] for r in load(a.sets / 'heldout200_ids.jsonl')]
    fx = {r['id']: r for r in fixed}
    items = [fx[i] if i in fx else {**panel[i], 'src': 'panel391'} for i in held]
    assert len(items) == 200
    if a.limit:
        f95 = [x for x in items if x['src'] == 'fixed95']
        pnl = [x for x in items if x['src'] != 'fixed95']
        items = [x for pair in zip(f95, pnl) for x in pair][:a.limit]
    hs_ids = set(held)
    calib = [(prompt_ids(tok, r['question']) + tok(r['answer'], add_special_tokens=False)['input_ids'])[:512]
             for k, r in panel.items() if k not in hs_ids][:a.calib]
    prompts = pc_prompts(tok, PC)[:a.pc_limit]
    a.out.mkdir(parents=True, exist_ok=True)
    cache = (a.reuse_cache or a.out) / 'qcache'
    cache.mkdir(exist_ok=True)
    base = load_model()
    hs = hessians(base, calib, (a.reuse_cache or a.out) / 'hessians.pt')
    reff = a.out / f'ref_fp32_{len(items)}_{len(prompts)}_{a.reference_kv}_{"full" if a.full_context else "ctx64"}.pt'
    if reff.exists():
        ref = torch.load(reff)
    else:
        KV['fmt'] = a.reference_kv
        rows, lps, gens, acc, item_gens = evaluate(base, tok, items, prompts, full_context=a.full_context)
        ref = {'lp': lps, 'gen': [g['gen_ids'] for g in gens],
               'item_gen': [g['gen_ids'] for g in item_gens], 'summary': summarize(rows, gens, acc, True)}
        torch.save(ref, reff)
        write_item_metrics(a.out, 'fp32', rows)
        (a.out / 'fp32.gens.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in gens))
        (a.out / 'fp32.items.gens.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in item_gens))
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
        model, info = build(base, d, hs, cache, calib[:16])
        t1 = time.time()
        rows, _, gens, acc, item_gens = evaluate(model, tok, items, prompts, ref, full_context=a.full_context)
        s = summarize(rows, gens, acc, False, item_gens)
        mods = getattr(model, '_rsp_mods', [])
        sat = sum(m.stats.get('sat', 0) for m in mods)
        tot = sum(m.stats.get('n', 0) for m in mods)
        s.update(spec=d, info=info, ssm=dict(SSM), conv=dict(CONV), sat_partials=sat, partials=tot, sat_frac=sat / tot if tot else 0.0,
                 tick=tick_for(d), build_s=round(t1 - t0), eval_s=round(time.time() - t1))
        summ[d['name']] = s
        write_item_metrics(a.out, d['name'], rows)
        (a.out / f"{d['name']}.gens.jsonl").write_text(''.join(json.dumps(g) + '\n' for g in gens))
        (a.out / f"{d['name']}.items.gens.jsonl").write_text(''.join(json.dumps(g) + '\n' for g in item_gens))
        sfile.write_text(json.dumps(summ, indent=1))
        print(d['name'], json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()
                                     if k in ('bpb', 'kl', 'top1', 'pc_match', 'pc_exact', 'sat_frac', 'eval_s')}),
              s['tick'] and s['tick']['token_ms'], flush=True)
        del model


@torch.no_grad()
def sensitivity(a, base, tok, items, hs, cache, ref, summ, sfile):
    """One block (all 9 matrices) or one matrix type (all 24 layers) in a.sens, rest a.sens_base.
    Weights are dequantized GPTQ codes in FP32 (mac=float): format sensitivity, not arithmetic."""
    sub_ref = {'lp': ref['lp'][:len(items)], 'gen': []}
    G = a.sens_group
    out = a.out / (f'sens.{a.sens}.on.{a.sens_base}.json' if G == 1
                   else f'sens.{a.sens}.on.{a.sens_base}.g{G}.n{len(items)}.json')
    res = json.loads(out.read_text()) if out.exists() else {}
    keys = ['base'] + [f'block{li}' for li in range(BLOCKS)] + [f'type:{t}' for t in TYPES]
    for key in keys:
        if key in res:
            continue
        plan = {'default': a.sens_base}
        if key.startswith('block'):
            li = int(key[5:])
            plan.update({f'{li}.{t}': a.sens for t in TYPES})
        elif key.startswith('type:'):
            plan[key[5:]] = a.sens
        pf = cache / f'plan_{a.sens}_{key.replace(":", "_")}.json'
        pf.write_text(json.dumps(plan))
        d = parse(f'fmt={a.sens_base},mac=float,plan={pf},name=s')
        model, _ = build(base, d, hs, cache)
        rows, _, _, acc, _ = evaluate(model, tok, items, [], sub_ref, full_context=a.full_context)
        ntok, kl_s, ag_s = acc
        res[key] = {'kl': kl_s / ntok, 'top1': ag_s / ntok, 'bpb': sum(r['bpb'] for r in rows) / len(rows)}
        out.write_text(json.dumps(res, indent=1))
        print(a.sens, key, res[key], flush=True)
        del model


if __name__ == '__main__':
    main()
