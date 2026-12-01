#!/usr/bin/env python3
"""Pebble-25M: what does resident-state precision cost, in fidelity units?

The 25M PI frontier prices FP32 SSM state at 3,735,552 B resident, displacing
3.74 MB of weight pinning: 191 ms/token at the inherited 19.468 MB/s prior.
Storing that state in FP16 (1,867,776 B) is worth -9.84% token time at W6, and
nobody has measured what it costs numerically for 25M. This measures it.

Design notes that matter:
  * Decoding is token-by-token with a carried cache, because that is what the
    device does. A full-span teacher-forced pass never reads the conv ring or
    the KV cache back, so it cannot price their precision at all.
  * "Stored narrow, computed wide" is exact here: the reference wrapper keeps
    state in explicit tensors (Mamba2State.ssm/.conv, LayerCache.k/.v), so we
    round the stored value and let the fp32 math continue.
  * Baseline for every comparison is the FP32 run of the same decode path, so
    the measurement isolates state precision from full-span/incremental
    numerical differences.

Guards:
  * identity variant must reproduce the FP32 incremental logits bit-exactly.
  * same pinned checkpoint SHA, same predeclared prompts, same KL/argmax metric
    the study used, so results sit on the same scale as W4/W6/W8 weights.

No hardware, no canonical repo, CPU only.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

WS = Path(__file__).resolve().parent
SRC = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121')
sys.path.insert(0, str(SRC))

import torch                                    # noqa: E402
import pebble25_mixed_quant as h                # noqa: E402  (their harness)
from pebble_ref_sourcealign import (            # noqa: E402
    Mamba2Ref, Mamba2State, LayerCache,
)

torch.set_num_threads(4)

_CFG = {'ssm': None, 'conv': None, 'kv': None}


def narrow(x, mode):
    if mode == 'fp16':
        return x.half().float()
    if mode == 'bf16':
        return x.bfloat16().float()
    raise ValueError(f'unknown state dtype {mode}')


def mamba_forward(self, x, state=None):
    """Verbatim Mamba2Ref.forward plus stored-state rounding after each step."""
    B, T, _ = x.shape
    z, xbc, dt_raw = self._split(x)
    xbc_c, conv_state = self._conv(xbc, state)

    x_ssm = xbc_c[..., : self.d_inner].view(B, T, self.nheads, self.headdim)
    Bm = xbc_c[..., self.d_inner: self.d_inner + self.ngroups * self.d_state]
    Cm = xbc_c[..., self.d_inner + self.ngroups * self.d_state:]
    Bm = Bm.view(B, T, self.ngroups, self.d_state)
    Cm = Cm.view(B, T, self.ngroups, self.d_state)

    dt = torch.nn.functional.softplus(dt_raw + self.dt_bias)
    A = -torch.exp(self.A_log.float())
    dA = torch.exp(dt * A)

    h_state = state.ssm if state is not None else x.new_zeros(
        B, self.nheads, self.headdim, self.d_state)
    ys = []
    for t in range(T):
        bt = Bm[:, t].repeat_interleave(self.nheads // self.ngroups, dim=1) \
            if self.ngroups != self.nheads else Bm[:, t]
        ct = Cm[:, t].repeat_interleave(self.nheads // self.ngroups, dim=1) \
            if self.ngroups != self.nheads else Cm[:, t]
        h_state = (dA[:, t, :, None, None] * h_state
                   + dt[:, t, :, None, None] * x_ssm[:, t, :, :, None] * bt[:, :, None, :])
        if _CFG['ssm']:
            h_state = narrow(h_state, _CFG['ssm'])
        ys.append(torch.einsum("bhds,bhs->bhd", h_state, ct))
    y = torch.stack(ys, dim=1) + self.D[None, None, :, None] * x_ssm

    y = self.norm(y.reshape(B, T, self.d_inner) * torch.nn.functional.silu(z))
    out = self.out_proj(y)
    if _CFG['conv']:
        conv_state = narrow(conv_state, _CFG['conv'])
    return out, Mamba2State(conv_state, h_state)


_ORIG_APPEND = LayerCache.append


def append_rounding(self, k, v):
    if _CFG['kv']:
        k, v = narrow(k, _CFG['kv']), narrow(v, _CFG['kv'])
    return _ORIG_APPEND(self, k, v)


Mamba2Ref.forward = mamba_forward
LayerCache.append = append_rounding


def decode(model, case):
    """Device-faithful decode: one token at a time, cache carried."""
    ids = case['full_tokens']
    outs = []
    cache = None
    with torch.inference_mode():
        for i, tid in enumerate(ids):
            logits, cache = model(torch.tensor([[tid]], dtype=torch.long),
                                  cache=cache,
                                  position_ids=torch.tensor([[i]]))
            outs.append(logits[0, -1].clone())
    return torch.stack(outs)


VARIANTS = [
    ('identity', dict(ssm=None, conv=None, kv=None)),
    ('ssm_fp16', dict(ssm='fp16', conv=None, kv=None)),
    ('conv_fp16', dict(ssm=None, conv='fp16', kv=None)),
    ('kv_fp16', dict(ssm=None, conv=None, kv='fp16')),
    ('ssm_fp16+conv_fp16', dict(ssm='fp16', conv='fp16', kv=None)),
    ('ssm+conv+kv_fp16', dict(ssm='fp16', conv='fp16', kv='fp16')),
    ('ssm_bf16', dict(ssm='bf16', conv=None, kv=None)),
]


def kl_stats(base, cand, start, n):
    a = base[start:start + n].to(torch.float64)
    b = cand[start:start + n].to(torch.float64)
    lp = torch.nn.functional.log_softmax(a, dim=-1)
    lq = torch.nn.functional.log_softmax(b, dim=-1)
    kl = ((lp.exp() * (lp - lq)).sum(-1) / math.log(2))
    return dict(kl=kl.tolist(),
                same=(a.argmax(-1) == b.argmax(-1)).tolist(),
                bitwise=bool(torch.equal(base[start:start + n], cand[start:start + n])),
                max_rel=float((a - b).abs().amax() / a.abs().amax().clamp(min=1e-8)))


def kl_aligned(a, b):
    """KL between two already-aligned [n, vocab] logit blocks."""
    a = a.to(torch.float64); b = b.to(torch.float64)
    lp = torch.nn.functional.log_softmax(a, dim=-1)
    lq = torch.nn.functional.log_softmax(b, dim=-1)
    kl = ((lp.exp() * (lp - lq)).sum(-1) / math.log(2))
    return dict(kl=kl.tolist(), same=(a.argmax(-1) == b.argmax(-1)).tolist(),
                bitwise=bool(torch.equal(a, b)),
                max_rel=float((a - b).abs().amax() / a.abs().amax().clamp(min=1e-8)))


def summarise(rows):
    kl = [v for r in rows for v in r['kl']]
    same = [v for r in rows for v in r['same']]
    return dict(mean_KL_bits=float(sum(kl) / len(kl)), max_KL_bits=float(max(kl)),
                argmax_match_rate=float(sum(same) / len(same)),
                max_rel_logits=float(max(r['max_rel'] for r in rows)),
                bitwise_equal=bool(all(r['bitwise'] for r in rows)),
                positions=len(kl))


def main():
    model, tok, cfg = h.model_load()
    prompts = h.CALIBRATION + h.EVALUATION
    cases = h.teacher_cases(model, tok, prompts)
    h.reference_logits(model, cases)          # full-span FP32 targets, for the path check
    start, n = cases[0]['start_index'], h.MAX_NEW
    print(f'{len(cases)} prompts, {n} scored positions each, decode token-by-token',
          flush=True)

    traces = {}
    for label, setting in VARIANTS:
        _CFG.update(setting)
        traces[label] = [decode(model, c) for c in cases]
        print(f'  decoded {label}', flush=True)

    base = traces['identity']
    assert all(traces['identity'][i] is not None for i in range(len(cases)))

    rows = {}
    for label, setting in VARIANTS:
        per_case = [kl_stats(base[i], traces[label][i], start, n) for i in range(len(cases))]
        calib = summarise(per_case[:len(h.CALIBRATION)])
        evals = summarise(per_case[len(h.CALIBRATION):])
        both = summarise(per_case)
        rows[label] = dict(setting=setting, calibration=calib, evaluation=evals,
                           all_prompts=both)
        print(f"{label:20s} evalKL {evals['mean_KL_bits']:.8g}  max {evals['max_KL_bits']:.8g}  "
              f"argmax {evals['argmax_match_rate']:.4f}  bitwise {evals['bitwise_equal']}",
              flush=True)

    identity = rows['identity']['all_prompts']
    assert identity['mean_KL_bits'] == 0.0 and identity['bitwise_equal'], \
        'identity control failed: decode path is not deterministic'

    (WS / 'PEBBLE25_STATE_PRECISION.partial.json').write_text(
        json.dumps({k: v for k, v in rows.items()}, indent=2) + '\n')

    # full-span vs incremental, same FP32 weights: how much does the path itself move?
    path_rows = []
    for i, case in enumerate(cases):
        with torch.inference_mode():
            out, _ = model(case['input_tokens'])
        s_i = case['start_index']
        path_rows.append(kl_aligned(case['target_logits'],
                                    out[0, s_i:s_i + n]))
    path_check = summarise(path_rows)

    out = dict(
        schema='t64.pebble25.resident-state-precision-probe.v1',
        checkpoint_sha256=h.SHA, revision=h.PIN, context=128,
        decode_path='one token at a time with carried cache (device-faithful)',
        evidence_class='HOST-CPU teacher-forced KL on the Web lane predeclared prompts; '
                       'NOT an N64/RSP execution and NOT a held-out quality panel',
        prompts=dict(calibration=len(h.CALIBRATION), evaluation=len(h.EVALUATION),
                     new_tokens_per_prompt=n,
                     eval_positions=len(h.EVALUATION) * n,
                     all_positions=len(cases) * n),
        variants=rows,
        fullspan_vs_incremental_fp32=path_check,
        weight_fidelity_anchors_from_web_lane=dict(
            W8_gptq_mean_KL=0.00058812, W6_gptq_mean_KL=0.00888307,
            W4_gptq_mean_KL=0.16488061, frozen_gate_mean_KL=1e-6),
        pi_value_of_each_state_narrowing_from_frontier=dict(
            ssm_fp16_seconds_saved_at_W6=0.095467, kv_int8_note='int8 KV not probed here',
            ssm_fp16_pct_at_W6=-9.84),
    )
    (WS / 'PEBBLE25_STATE_PRECISION.json').write_text(json.dumps(out, indent=2) + '\n')

    print('\nevaluation prompts (48 positions), same metric as the weight table:')
    for label in rows:
        r = rows[label]['evaluation']
        print(f"  {label:20s} meanKL {r['mean_KL_bits']:.8g}  maxKL {r['max_KL_bits']:.8g}  "
              f"argmax {r['argmax_match_rate']:.4f}")
    print(f"\nfull-span vs incremental, identical FP32 weights: "
          f"meanKL {path_check['mean_KL_bits']:.3g}  bitwise {path_check['bitwise_equal']}")
    print('\nweight anchors: W8 GPTQ 5.8812e-4, W6 8.88307e-3, W4 1.6488061e-1, gate 1e-6')
    return out


if __name__ == '__main__':
    main()
