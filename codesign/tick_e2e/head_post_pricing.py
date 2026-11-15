"""Opt-in pricing of the token head and post-processing CPU events from existing CPU group prices (replay_phases(head_post=True)).

Source map (guest ROM token loop; elements are source constants, prices are the existing calibrated groups, no fitted residual):
  head   input_decode      guest_binding.h:g3_read_input -> input_row.h:g3_input_decode, 512 int4*scale -> float   q6_to_float probe, n=512
  tail   final_norm_quant  rank_head.h caller, 512-vector norm + quantize                                           cpu_whole_numerics norm_quant, 512
         head_rank_quant   rank_head.h: rank[i]=q6[i]*f (128) + t64_quantize_act(128)                              q6_to_float n=128 + activation_quant 128
  post   logits_and_argmax rank_head.h: 16384 x (q6 -> float store + compare)                                       q6_to_float probe slope x 16384 (EXTRAPOLATED)
         sample_t75        t75_sampler.c:t64_t75_select, 16384                                                      sampler_calibration (already priced)
  L0     engram_cpu        x5v6_main.c:engram_real: decode 8 rows x 64 + t64_quantize_act(512)                      q6_to_float n=512 + activation_quant 512
         engram_apply      x5r_epilogue over 512                                                                    residual_add 512 (lower bound; epilogue also norms)
  post   router_input      trained_router.h: rms over 512 + scale                                                   cpu_numerics_stream fpu cycles
         router_next       trained_router.h: 10 layers x 10 experts x 512 MACs + 10 expf                            fpu_add_chain cycles/element
  not priced (no group measured): runtime_end (stream_token_end: sd_service, chain_token_end), route_publish, sampler_history.
Cycles are CPU cycles; cycles_per_count converts to Count ticks.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from .group_pricing import NUMERICS, PROBE_CPU, interpolate, probe_cpu_ticks
from .inventory import Quantity

STREAM = json.loads((Path(__file__).with_name('cpu_numerics_stream_calibration.json')).read_text())
CYC = STREAM['cycles_per_count']
FPU = {k: v['cycles_per_element'] for k, v in STREAM['cases'].items()}
SRC = 'codesign/tick_e2e/head_post_pricing.py'
ROUTER_LAYERS, ROUTER_EXPERTS, D = 10, 10, 512


def _numerics(case, n):
    m = NUMERICS['cases'][case]
    return Fraction(str(m['intercept_ticks'])) + n * Fraction(str(m['ticks_per_element']))


def _q6(n, profile='lower'):
    got = probe_cpu_ticks('q6_to_float', n, profile)
    return got[0] if got else None


def _q6_extrapolated(n):
    """Affine through the 128 and 640 probe medians (same loop shape; outside the probed range for n > 704)."""
    s = PROBE_CPU['q6_to_float']
    (x0, y0), (x1, y1) = [(m, Fraction(str(s[m]['p25']))) for m in (128, 640)]
    return y0 + Fraction(n - x0, x1 - x0) * (y1 - y0)


def _cycles(c):
    return Fraction(str(c)) / Fraction(str(CYC))


def head_post_ticks() -> dict:
    """event suffix (after 'token.') -> (ticks, basis)."""
    rms = D * (FPU['fpu_add_chain'] + 2 * FPU['fpu_mul_independent']) + FPU['fpu_div_chain'] + FPU['fpu_sqrt_chain']
    macs = ROUTER_LAYERS * ROUTER_EXPERTS * D * FPU['fpu_add_chain']
    return {
        'input_decode': (_q6(D), 'q6_to_float probe n=512 (interpolated)'),
        'final_norm_quant': (_numerics('norm_quant', D), 'cpu_whole_numerics norm_quant, 512 elements'),
        'head_rank_quant': (_q6(128) + _numerics('activation_quant', 128), 'q6_to_float n=128 + activation_quant 128'),
        'logits_and_argmax': (_q6_extrapolated(16384), 'q6_to_float affine slope x 16384, EXTRAPOLATED'),
        'engram_cpu': (_q6(D) + _numerics('activation_quant', D), 'q6_to_float n=512 + activation_quant 512'),
        'engram_apply': (_numerics('residual_add', D), 'residual_add 512 (lower bound)'),
        'router_input': (_cycles(rms), 'fpu cycles: 512 x (add chain + 2 mul) + div + sqrt'),
        'router_next': (_cycles(macs), 'fpu_add_chain %.0f cycles x %d MACs' % (FPU['fpu_add_chain'], ROUTER_LAYERS * ROUTER_EXPERTS * D)),
    }


def price_head_post(events, prices):
    """prices with the mapped head/post CPU events priced; events already priced (nonzero) are left alone."""
    table = head_post_ticks()
    out = dict(prices)
    for e in events:
        name = e.id.split('.', 2)[2] if e.id.count('.') >= 2 and e.id.split('.')[1] == 'token' else None
        if name in table and e.resources == ('cpu',) and e.id in out and out[e.id].value == 0:
            ticks, basis = table[name]
            out[e.id] = Quantity(-(-ticks.numerator // ticks.denominator), 'cp0_tick', 'ANALYTIC-from-MEASURED-PHYS', SRC,
                                 basis, 'mapped from existing group prices; no fitted residual; warm, no RSP/PI contention')
    return out
