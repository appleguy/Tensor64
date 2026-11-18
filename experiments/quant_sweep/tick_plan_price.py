#!/usr/bin/env python3
"""Tick ms/token for Monad format plans (per-matrix weight formats + KV format), context 64 (b-5fbif.8).

Mirrors codesign/event_sim/quant_decode_cost.kernel_breakdown/token_row (b-nw4x0) but per matrix, so a mixed-precision
plan can be priced. Other constants are frozen copies of that module and of checkpoint_tick.predict(Monad, ctx); when the
codesign package imports (t64-event-sim venv) test_tick_plan_price.py checks they still reproduce token_row exactly.
Labels: PI = FLOOR at MEASURED-PHYS 2.4078 ticks/B; SP DMA = MEASURED-PHYS 365.53 MB/s with PI contention; RSP cycles/MAC per
format below (only w4_g64 0.518 is MEASURED-PHYS; the rest EXTRAPOLATED/ANALYTIC/ASSUMED as labelled);
attention = SIM-TICK (Falcon-calibrated, extrapolated to Monad), KV bytes scale only attention_reduce; KV dequant unpriced.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codesign.event_sim.quant_decode_cost import SP_DMA_BYTES_PER_S, SP_DMA_PI_SLOWDOWN

PI_TICKS_PER_BYTE, TICKS_PER_MS = 2.4078, 46875.0
RSP_MHZ = 62.5
ANCHOR = RSP_MHZ / 120.662  # 0.518 cyc/MAC MEASURED-PHYS ScaledGemv_Batch (INT4, 64-input groups)
T_DOT, T_LOAD_VEC, T_REDUCE, T_EPI64, T_RESIDUAL = 0.125, 0.125, 0.0234, 0.0547, 0.084
# checkpoint_tick.predict(PleIAs/Monad, ctx) attention events, ms (SIM-TICK)
ATTN = {32: dict(rope=7.340288, dots=119.526336, softmax=23.620458666666668, reduce=557.0740053333334, other=447.820096),
        48: dict(rope=7.367829333333333, dots=179.70429866666666, softmax=34.983232, reduce=832.9439573333333, other=447.820096),
        64: dict(rope=7.3953706666666665, dots=239.88226133333333, softmax=46.345984, reduce=1108.8139093333334, other=447.820096)}
LAYERS = 64
MATS = [('q_proj', 256, 256), ('k_proj', 256, 256), ('v_proj', 256, 256), ('o_proj', 256, 256),
        ('gate_proj', 768, 256), ('up_proj', 768, 256), ('down_proj', 256, 768)]
HEAD = ('lm_head', 8192, 256)


def _row_cyc(in_dim: int) -> float:
    return T_DOT + T_LOAD_VEC + T_REDUCE + T_EPI64 * 64 / in_dim + T_RESIDUAL


# format -> (code bits on medium, group or 'row', scale bytes per group, row-base bytes, cycles/MAC fn, label, dmem factor)
# dmem factor: SP-DMA bytes / PI bytes (2-byte Q15 expansion for LUT formats decoded off-RSP).
PRICE = {
    'fp32': (32, 'row', 0, 0, _row_cyc, 'reference only (not a console format)', 1.0),
    'w16_row': (16, 'row', 0, 0, _row_cyc, 'EXTRAPOLATED (b-nw4x0 ledger)', 1.0),
    'w8_lpv_row': (8, 'row', 2, 0, _row_cyc, 'EXTRAPOLATED (b-nw4x0 ledger)', 1.0),
    'w8_luv_row': (8, 'row', 2, 0, _row_cyc, 'EXTRAPOLATED (b-nw4x0 ledger)', 1.0),
    'w8_g32': (8, 32, 2, 2, lambda i: _row_cyc(i) + 2 * T_EPI64, 'ANALYTIC (row ledger + g32 epilogue)', 1.0),
    'w6_g32': (6, 32, 2, 2, lambda i: 0.65 + 2 * T_EPI64, 'ASSUMED 0.65 unpack (no source) + g32 epilogue', 1.0),
    'w4_g64': (4, 64, 2, 2, lambda i: ANCHOR, 'MEASURED-PHYS anchor 0.518', 1.0),
    'w4_g32': (4, 32, 2, 2, lambda i: ANCHOR + T_EPI64, 'EXTRAPOLATED (anchor + g32 epilogue)', 1.0),
    'w4m_g32': (4, 32, 2, 2, lambda i: ANCHOR + T_EPI64, 'EXTRAPOLATED (anchor + g32 epilogue)', 1.0),
    'w4m_g64': (4, 64, 2, 2, lambda i: ANCHOR, 'MEASURED-PHYS anchor 0.518', 1.0),
    'w3m_g32': (3, 32, 2, 2, lambda i: 0.60 + 2 * T_EPI64, 'ASSUMED 0.60 (int3_group64, no source) + g32 epilogue', 1.0),
    'w2om_g32': (2, 32, 2, 2, lambda i: 0.735 + 2 * T_EPI64, 'ANALYTIC frozen ternary_2bit 0.735 + g32 epilogue', 1.0),
    'w4o_g32': (4, 32, 2, 2, lambda i: ANCHOR + T_EPI64, 'EXTRAPOLATED (as w4_g32; odd grid = 2n-15 folded into sums)', 1.0),
    'w3_g32': (3, 32, 2, 2, lambda i: 0.60 + 2 * T_EPI64, 'ASSUMED 0.60 (int3_group64, no source) + g32 epilogue', 1.0),
    'w3o_g32': (3, 32, 2, 2, lambda i: 0.60 + 2 * T_EPI64, 'ASSUMED as w3_g32', 1.0),
    'w2o_g32': (2, 32, 2, 2, lambda i: 0.735 + 2 * T_EPI64, 'ANALYTIC frozen ternary_2bit 0.735 + g32 epilogue', 1.0),
    'w2o_g16': (2, 16, 2, 2, lambda i: 0.735 + 4 * T_EPI64, 'ANALYTIC frozen ternary_2bit 0.735 + g16 epilogue', 1.0),
    't_g32': (2, 32, 2, 2, lambda i: 0.735 + 2 * T_EPI64, 'ANALYTIC frozen ternary_2bit 0.735 + g32 epilogue', 1.0),
    't_g64': (2, 64, 2, 2, lambda i: 0.735 + T_EPI64, 'ANALYTIC frozen ternary_2bit 0.735 + g64 epilogue', 1.0),
    't_row': (2, 'row', 2, 0, lambda i: 0.735, 'ANALYTIC frozen ternary_2bit_row 0.735', 1.0),
    't158_row': (1.6, 'row', 2, 0, lambda i: 1.136, 'ANALYTIC frozen ternary_5trit_row 1.136 (Ares K=40 only)', 1.0),
    'bfp4_e3_g16': (4, 16, 3 / 8, 2, lambda i: ANCHOR + 2 * T_EPI64, 'ASSUMED (anchor unpack + shift epilogue per 16)', 1.0),
    'bfp4_e3_g32': (4, 32, 3 / 8, 2, lambda i: ANCHOR + T_EPI64, 'ASSUMED (anchor unpack + shift epilogue per 32)', 1.0),
    'bfp3_e3_g16': (3, 16, 3 / 8, 2, lambda i: 0.60 + 2 * T_EPI64, 'ASSUMED (3-bit unpack + shift epilogue)', 1.0),
    'nf4_g32': (4, 32, 2, 2, _row_cyc, 'UNPRICED LUT decode (RDP TLUT or CPU); RSP runs W16 kernel; lower bound', 4.0),
    'nf3_g32': (3, 32, 2, 2, _row_cyc, 'UNPRICED LUT decode; lower bound', 16 / 3),
}
KV_BYTES = {'fp32': 4.0, 'fp16': 2.0, 'q15_raw': 2.0, 'q15_h64': 2 + 2 / 64, 'int8_h64': 1 + 2 / 64, 'int8_pow2': 1 + 1 / 64,
            'int6_h64': 0.75 + 2 / 64, 'int4_h64': 0.5 + 2 / 64, 'int4_g16': 0.5 + 2 / 16, 'k8v4': 0.75 + 2 / 64, 'k4v8': 0.75 + 2 / 64}


def mat_cost(fmt: str, out: int, inp: int, count: int = 1) -> dict:
    bits, g, sb, rb, cyc, label, dm = PRICE[fmt]
    groups = 1 if g == 'row' else math.ceil(inp / g)
    b = (math.ceil(out * inp * bits / 8) + out * groups * sb + out * rb) * count
    b = int(math.ceil(b))
    return {'bytes': b, 'pi_ms': b * PI_TICKS_PER_BYTE / TICKS_PER_MS, 'sp_ms': b * dm / SP_DMA_BYTES_PER_S * SP_DMA_PI_SLOWDOWN * 1e3,
            'rsp_ms': out * inp * count * cyc(inp) / (RSP_MHZ * 1e3), 'macs': out * inp * count, 'label': label}


def plan_cost(plan: dict, head: str = 'w8_lpv_row', kv: str = 'fp16', ctx: int = 64) -> dict:
    """plan: {matrix name: fmt} applied to all layers, or {(layer, name): fmt}; missing entries use plan['default']."""
    tot = {'bytes': 0, 'pi_ms': 0.0, 'sp_ms': 0.0, 'rsp_ms': 0.0, 'macs': 0}
    labels = set()
    for li in range(LAYERS):
        for name, o, i in MATS:
            f = plan.get((li, name), plan.get(name, plan.get('default')))
            c = mat_cost(f, o, i)
            labels.add(f'{f}: {c["label"]}')
            for k in tot:
                tot[k] += c[k]
    c = mat_cost(head, HEAD[1], HEAD[2])
    labels.add(f'{head}: {c["label"]}')
    for k in tot:
        tot[k] += c[k]
    a = ATTN[ctx]
    attn = a['rope'] + a['dots'] + a['softmax'] + a['other'] + a['reduce'] * KV_BYTES[kv] / 2.0
    weights = max(tot['pi_ms'], tot['sp_ms'], tot['rsp_ms'])
    bound = max(('pi_ms', 'sp_ms', 'rsp_ms'), key=lambda k: tot[k])
    return {**{k: round(v, 2) if isinstance(v, float) else v for k, v in tot.items()},
            'bpw': round(tot['bytes'] * 8 / tot['macs'], 4), 'attention_ms': round(attn, 2), 'kv': kv, 'ctx': ctx,
            'weights_ms_overlap': round(weights, 2), 'token_ms': round(weights + attn, 2), 'bound': bound,
            'token_ms_serial': round(tot['pi_ms'] + tot['sp_ms'] + tot['rsp_ms'] + attn, 2), 'labels': sorted(labels)}


if __name__ == '__main__':
    import json
    for f in ('w8_lpv_row', 'w16_row', 'w4_g32', 'w4_g64', 'w3_g32', 'w2o_g32', 't_g64', 'bfp4_e3_g16', 'nf4_g32'):
        r = plan_cost({'default': f}, head=f if f != 'nf4_g32' else 'w4_g32', kv='fp16')
        print(f, json.dumps({k: r[k] for k in ('bpw', 'pi_ms', 'sp_ms', 'rsp_ms', 'attention_ms', 'token_ms', 'bound')}))
