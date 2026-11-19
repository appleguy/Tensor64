#!/usr/bin/env python3
"""Tick ms/token for Falcon-H1-Tiny-90M weight-format plans at context 64 (b-5fbif.11, SIM-TICK).

Per-matrix pricing, same byte/cycle model as tick_plan_price.py (b-5fbif.8) — PI FLOOR at the
MEASURED-PHYS 2.4078 ticks/B, SP DMA at 365.53 MB/s with PI contention, RSP cycles/MAC per format (only
w4_g64 0.518 is MEASURED-PHYS; the rest carry their own label). Fixed per-token Falcon events are
derived from codesign/event_sim/checkpoint_tick.predict(falcon, 64) for the pinned geometry
(24 layers, d 512, 8/2 heads x 64, FFN 768, Mamba2 d_ssm 768/d_state 64/n_heads 24,
in_proj 1688x512, out_proj 512x768, vocab 32768 tied):

  Mamba2 prep/scan/gate carry over the legacy physical INT16/RSP scan interval (SIM-TICK).
  Attention excludes those nested Mamba counters, and its reduce term scales with KV bytes per element.
The checkpoint MLP/norm/other residual and vocab-head counter mix matrix work with
unisolated non-matrix work and are excluded, not additive to priced matrices. Norm,
residual and head-selection overhead remains unpriced, so this is a partial estimate.

Weights overlap (max of PI, SP DMA, RSP) and attention is added, as in tick_plan_price; the
serial sum of modeled terms (PI + SP DMA + RSP + fixed) is reported only
when all matrix decode stages have a price. Neither number is physical timing.

  python3 tick_falcon.py            -> the format grid for the note
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tick_plan_price as TP  # noqa: E402

PI_TICKS_PER_BYTE, TICKS_PER_MS = TP.PI_TICKS_PER_BYTE, TP.TICKS_PER_MS
SP_DMA_BYTES_PER_S, SP_DMA_PI_SLOWDOWN = TP.SP_DMA_BYTES_PER_S, TP.SP_DMA_PI_SLOWDOWN
RSP_MHZ = TP.RSP_MHZ
ROW_CYC, EPI = TP._row_cyc, TP.T_EPI64
ANCHOR = TP.ANCHOR

LAYERS = 24
MATS = [('q_proj', 512, 512), ('k_proj', 128, 512), ('v_proj', 128, 512), ('o_proj', 512, 512),
        ('in_proj', 1688, 512), ('out_proj', 512, 768),
        ('gate_proj', 768, 512), ('up_proj', 768, 512), ('down_proj', 512, 768)]
HEAD = ('lm_head', 32768, 512)

_EVENTS = TP.checkpoint_events("tiiuae/Falcon-H1-Tiny-90M-Instruct", 64)
FIXED_MS = {'mamba': sum(ms for name, ms in _EVENTS.items() if name.startswith('Mamba2_'))}
ATTN = {name.removeprefix('attention_'): ms for name, ms in _EVENTS.items() if name.startswith('attention_')}
# ANALYTIC lower bound: one 8-lane instruction per eight butterfly outputs;
# excludes normalization, shuffles, loads and stores. Blocks match RSPHad._had_bs.
def hadamard_ms(inp: int) -> float:
    block = inp & -inp
    return inp * (block.bit_length() - 1) / (8 * RSP_MHZ * 1000)


# format -> (code bits, group or 'row', scale bytes per group, row-base bytes, cycles/MAC fn, label, dmem factor)
PRICE = dict(TP.PRICE)
PRICE['c4_g32'] = (4, 32, 2, 2, None, 'UNPRICED LUT (mu-law DMEM table); RSP runs a W16 row kernel, lower bound', 4.0)
PRICE['c4_g16'] = (4, 16, 2, 2, None, 'UNPRICED LUT (mu-law DMEM table); lower bound', 4.0)
# Cubic expansion is expected in-lane, so carry the packed input cost,
# not an off-RSP Q15 expansion and not the unrelated compand measurement.
PRICE['w4c3_g32'] = (4, 32, 2, 2, None, 'UNPRICED in-lane cubic decode', 1.0)
# NF rows include an extrapolated W16 GEMV after expansion, but the
# external codebook expansion itself has no price or proved engine.
UNPRICED_DECODE = frozenset({'nf4_g32', 'nf3_g32', 'c4_g32', 'c4_g16', 'w4c3_g32'})
# K-quant-like formats (b-5fbif.27): 6-bit integer sub-scale per g32 group (0.75 B), fp16 row base.
# Cycles are ASSUMED (SIM-TICK, no physical source): w4s = w4_g32; w5s adds ~0.12 cyc/MAC for the bit-plane OR/shift
# on top of the INT4 anchor; w6s keeps the w6_g32 assumption (0.65) with the g32 epilogue.
PRICE['w4s_g32'] = (4, 32, 0.75, 2, lambda i: TP.ANCHOR + TP.T_EPI64, 'ASSUMED as w4_g32 (integer sub-scale epilogue)', 1.0)
PRICE['w5s_g32'] = (5, 32, 0.75, 2, lambda i: TP.ANCHOR + 0.12 + TP.T_EPI64,
                    'ASSUMED anchor + 0.12 bit-plane unpack + g32 epilogue', 1.0)
PRICE['w6s_g32'] = (6, 32, 0.75, 2, lambda i: 0.65 + 2 * TP.T_EPI64, 'ASSUMED 0.65 unpack + g32 epilogue', 1.0)
KV_BYTES = dict(TP.KV_BYTES)
RDARAM = {'stock': 4 << 20, 'expanded': 8 << 20}
SD64 = 64 << 20


def mat_cost(fmt: str, out: int, inp: int, count: int = 1) -> dict:
    bits, g, sb, rb, cyc, label, dm = PRICE[fmt]
    groups = 1 if g == 'row' else math.ceil(inp / g)
    b = math.ceil(out * inp * bits / 8) + out * groups * sb + out * rb
    b = int(math.ceil(b)) * count
    rsp_ms = None if cyc is None else out * inp * count * cyc(inp) / (RSP_MHZ * 1e3)
    return {'bytes': b, 'pi_ms': b * PI_TICKS_PER_BYTE / TICKS_PER_MS,
            'sp_ms': b * dm / SP_DMA_BYTES_PER_S * SP_DMA_PI_SLOWDOWN * 1e3,
            'rsp_ms': rsp_ms, 'macs': out * inp * count, 'label': label}


def attention_ms(kv: str = 'fp16', ctx: int = 64) -> float:
    if ctx != 64:
        raise ValueError('only ctx 64 priced here')
    if kv == 'fp32':
        kv = 'fp16'  # weight study: KV held at fp16 unless a KV format is named
    bpe = KV_BYTES[kv]
    return ATTN['rope'] + ATTN['dots'] + ATTN['softmax'] + ATTN['other'] + ATTN['reduce'] * bpe / 2.0


def fits(b: int) -> str:
    if b <= RDARAM['stock']:
        return 'RDRAM 4 MiB (stock)'
    if b <= RDARAM['expanded']:
        return 'RDRAM 4 MiB stock / 8 MiB expanded'
    if b <= SD64:
        return 'SC64 SDRAM 64 MiB (resident)'
    return 'SC64 SDRAM 64 MiB resident core + SD stream'


def plan_cost(plan: dict, head: str = 'w8_lpv_row', kv: str = 'fp16', ctx: int = 64,
              had: bool = False) -> dict:
    """plan: {matrix name: fmt} for all layers, or {(layer, name): fmt}; plan['default'] fills the rest."""
    tot = {'bytes': 0, 'pi_ms': 0.0, 'sp_ms': 0.0, 'rsp_ms': 0.0, 'macs': 0}
    labels, unpriced = set(), set()
    for li in range(LAYERS):
        for name, o, i in MATS:
            f = plan.get((li, name), plan.get(name, plan.get('default')))
            c = mat_cost(f, o, i)
            labels.add(f'{f}: {c["label"]}')
            if f in UNPRICED_DECODE or c['rsp_ms'] is None:
                unpriced.add(f)
            for k in tot:
                tot[k] += c[k] if c[k] is not None else 0
    c = mat_cost(head, HEAD[1], HEAD[2])
    labels.add(f'{head}: {c["label"]}')
    if head in UNPRICED_DECODE or c['rsp_ms'] is None:
        unpriced.add(head)
    for k in tot:
        tot[k] += c[k] if c[k] is not None else 0
    attn = attention_ms(kv, ctx)
    fixed = sum(FIXED_MS.values())
    # Unknown stage prices never erase contributed work from other formats.
    bound = max(('pi_ms', 'sp_ms', 'rsp_ms'), key=lambda k: tot[k])
    weights = tot[bound]
    body_bytes = tot['bytes']
    had_ms = round(LAYERS * sum(hadamard_ms(i) for _, _, i in MATS), 2) if had else 0.0
    return {**{k: round(v, 2) if isinstance(v, float) else v for k, v in tot.items()},
            'bpw': round(body_bytes * 8 / tot['macs'], 4), 'attention_ms': round(attn, 2),
            'fixed_ms': round(fixed, 2), 'kv': kv, 'ctx': ctx, 'had_ms': had_ms,
            'weights_ms_overlap': round(weights, 2), 'token_ms': round(weights + fixed + attn + had_ms, 2),
            'token_ms_serial': None if unpriced else
            round(tot['pi_ms'] + tot['sp_ms'] + tot['rsp_ms'] + fixed + attn + had_ms, 2),
            'bound': bound, 'unpriced': sorted(unpriced), 'bytes': body_bytes, 'fits': fits(body_bytes),
            'labels': sorted(labels)}


if __name__ == '__main__':
    import json
    for f in ('w16_row', 'w8_lpv_row', 'w8_g32', 'w4_g32', 'w4_g64', 'bfp4_e3_g16', 'w4c3_g32', 'c4_g32',
              'w3_g32', 'bfp3_e3_g16', 'w2o_g16', 't_g32', 't_g64', 'nf4_g32'):
        r = plan_cost({'default': f}, kv='fp16')
        print(f, json.dumps({k: r[k] for k in ('bpw', 'bytes', 'pi_ms', 'sp_ms', 'rsp_ms',
                                               'attention_ms', 'token_ms', 'bound', 'fits', 'unpriced')}))
