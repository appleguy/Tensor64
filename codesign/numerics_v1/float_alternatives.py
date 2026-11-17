"""Price the float32 survivors of the G3 runtime with fixed-point alternatives.

One row per class in FLOAT32_CENSUS.md. Every number is MEASURED-HOST (read from
the DEV stats under PRIVATE, or a CPU recomputation of a closed-form
real-arithmetic bound) or UNMEASURED; no Tick or physical numbers appear here.
A row whose measurement file is absent degrades to UNMEASURED.
"""
import json
import math
from pathlib import Path
import sys

from .rms_bounds import rms512_bound, INTEGER_ROUNDING_BOUND

PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/numerics_v1')
MEASURED, UNMEAS = 'MEASURED-HOST', 'UNMEASURED'
LABELS = (MEASURED, UNMEAS)
OUT = Path(__file__).with_name('float_alternatives.json')
H = 2 ** -24  # Q24 table rounding


def gate_bound(n_logits=10):
    """Census router bound: real arithmetic, <=n representable logits."""
    return 1/256 + n_logits*(math.exp(-16) + 1/2048 + H) + 2**-17


def attention_bound(n_keys=8):
    return 1/256 + (n_keys + 1)*(math.exp(-16) + 1/2048 + H) + 2**-17


def epilogue_bound(abs_dot):
    return abs_dot/2**38 + 2**-17


def sampler_bound(scale, max_factor=169):
    return max_factor*scale/2


def _load(name):
    try:
        return json.loads((PRIVATE/name).read_text())
    except (OSError, ValueError):
        return None


def _val(v, label=MEASURED):
    return {'value': v, 'label': label if v is not None else UNMEAS}


def _unmeasured(missing):
    return {'label': UNMEAS, 'value': None, 'missing_measurement': missing}


def _row(op, current, fmt, bound, source, candidate_status):
    return {'op': op, 'current_float_use': current, 'fixed_point_format': fmt,
            'error_bound': bound, 'measurement_source': source,
            'candidate_status': candidate_status}


def build():
    dev, rms, epi, hyb = (_load(n) for n in ('dev_stats.json', 'rms_bound_stats.json',
                                             'epilogue_dev.json', 'hybrid_preserve_quality.json'))
    rows = []

    # Router gate
    if dev:
        r = dev['router_fixed_q8_8_lut16_q24_gate_q16']
        b = {'label': MEASURED, 'observed_max_gate_abs_error': r['max_gate_abs_error'],
             'analytic_real_arithmetic_bound': gate_bound(),
             'analytic_bound_assumes': '<=10 logits, no clipping, excludes float eval and upstream router dot',
             'observed_argmax_changes': r['argmax_changes'], 'vectors': r['vectors'],
             'route_exact': r['argmax_changes'] == 0}
        src = 'dev_stats.json router_fixed_q8_8_lut16_q24_gate_q16; bound recomputed on CPU'
    else:
        b, src = _unmeasured('dev_stats.json router gate run'), 'dev_stats.json missing'
    rows.append(_row('router_gate', 'softmax over float trainer logits (trained_router.h)',
                     'Q8.8 logits, Q0.24 exp LUT (257 entries, h=1/16), u32 Q16.16 gate', b, src,
                     'not deployed; one argmax change on DEV, see route_preserving'))

    p = _load('route_preserve_stats.json')
    if p:
        rp = p['route_preserving']
        b = {'label': MEASURED, 'changed_float_routes': rp['changed_float_routes'],
             'float_ties': rp['float_ties'], 'gate_disagreements_vs_fixed_gate': rp['disagreed_gate'],
             'vectors': rp['vectors']}
    else:
        b = _unmeasured('route_preserve_stats.json')
    rows.append(_row('router_route_preserving', 'argmax of float router logits',
                     'CPU f32 unique-max expert id kept; gate from router_gate fixed path', b,
                     'route_preserve_stats.json', 'not deployed; not f32 bit-exact gate'))

    # RMS
    if dev:
        s = dev['stats']['rms_input']
        q = dev['rms_block_q11_integer_sqrt_float_weight']
        rb = {'label': MEASURED, 'observed_max_abs_error': q['max_abs_error'],
              'vectors': q['vectors'], 'accumulator_max': q['accumulator_max'],
              'saturated': q['saturated'], 'q8_8_input_saturated': s['saturated'],
              'q8_8_input_range': [s['min'], s['max']], 'weights': 'original float (not quantized)'}
        if rms:
            w = rms['rms_weighted_real_error_bound']
            rb.update(per_vector_bound_min=w['min_bound'], per_vector_bound_max=w['max_bound'],
                      max_error_to_bound_ratio=w['max_error_bound_ratio'])
        rb['worst_case_zero_sum_bound'] = math.sqrt(512)
        rb['integer_rounding_term'] = INTEGER_ROUNDING_BOUND
        rb['sanity_bound_example'] = rms512_bound([1000]*512, 0)
        src = 'dev_stats.json rms_block_q11..., rms_bound_stats.json; rms_bounds.py recomputed'
    else:
        rb, src = _unmeasured('dev_stats.json RMS run'), 'dev_stats.json missing'
    rows.append(_row('rms_norm', 'float sum of squares and rsqrt (trained_router.h, shared decoder)',
                     'per-512-row power-of-two scale, s11 codes, s32/s64 sum of squares, integer sqrt, Q16 out; Q8.8 input rejected (saturates)',
                     rb, src, 'not deployed; integer weight quantization and reciprocal impl unmeasured'))

    # Attention softmax
    if dev:
        a = dev['attention_q8_8_lut16_q24_prob_q16']
        sc = dev['stats']['attention_scores']
        ab = {'label': MEASURED, 'observed_max_prob_abs_error': a['max_prob_abs_error'],
              'analytic_real_arithmetic_bound_8_keys': attention_bound(),
              'observed_argmax_changes': a['argmax_changes'], 'vectors': a['vectors'],
              'score_range': [sc['min'], sc['max']], 'clipped': a['clipped_logits'],
              'unmeasured_parts': 'quantized Q/K dot, value aggregation, contexts longer than 8, whole-kernel error'}
        src = 'dev_stats.json attention_q8_8_lut16_q24_prob_q16; bound recomputed on CPU'
    else:
        ab, src = _unmeasured('dev_stats.json attention run'), 'dev_stats.json missing'
    rows.append(_row('attention_softmax', 'float QK^T/sqrt(64) softmax (attention_pipeline.h)',
                     'Q8.8 scores, Q0.24 exp LUT, Q16 integer division', ab, src,
                     'not deployed; 4 top-probability position changes on DEV'))

    # Q6 epilogue
    if epi:
        mx = 1386254  # |dot| max, head B (census)
        eb = {'label': MEASURED, 'observed_isolated_max_error_head_a': epi['rank_max_error'],
              'observed_isolated_max_error_head_b': epi['isolated_head_b_max_error'],
              'observed_two_epilogue_cascade_max_logit_error': epi['two_epilogue_cascade_max_error'],
              'top1_changes_raw': epi['raw_top1_changes'], 'top1_changes_sampler': epi['sampler_top1_changes'],
              'analytic_bound_formula': 'abs(dot)/2^38 + 2^-17',
              'analytic_bound_at_max_observed_abs_dot_1386254': epilogue_bound(mx),
              'unmeasured_parts': 'guest Q6 dot and scale ranges, integer requantizer, FFN/tile epilogues, whole-pipeline error'}
        src = 'epilogue_dev.json (host head simulation, not guest trace); bound recomputed on CPU'
    else:
        eb, src = _unmeasured('epilogue_dev.json head simulation'), 'epilogue_dev.json missing'
    rows.append(_row('q6_epilogue', 'float scale multiply and requantization (tile_epilogue.h, ffn_overlap.h, rank_head.h)',
                     's32 dot x u0.31 scale -> s16.16 via s64 product, nearest ties away, overflow rejected', eb, src,
                     'not deployed; only head A/B measured'))

    ops = (_load('ops_dev_stats.json') or {}).get('ops')

    def _ops(group, keep):
        g = (ops or {}).get(group)
        if not g:
            return None
        return {k: {f: v for f, v in g[k].items() if f in keep} for k in g}

    keep = ('min', 'max', 'q8_8_saturated', 'q8_8_roundtrip_max_abs_error', 'fixed_max_abs_error',
            'fixed_q8_8_max_abs_error', 'fixed_q8_8_max_abs_logit_error', 'top1_changes', 'vectors',
            'lut_max_abs_error', 'lut_gate_max_abs_error', 'lut_saturated_domain',
            's16_q0_15_scale_range', 'scale_unrepresentable_below_2^-15')
    src_ops = 'ops_dev_stats.json (ops_dev_stats.py: 8 DEV windows x 8 tokens, host simulation, not guest trace)'
    guest = 'guest trace equivalence and whole-kernel error'
    r = _ops('input_row', keep)
    rows.append(_row('input_row_dequant', 'int code times float scale (input_row.h)',
                     's16 code x per-row Q0.15 scale, scale carried to consumers',
                     {'label': MEASURED, 'ops': r, 'unmeasured_parts': guest} if r else
                     _unmeasured('ops_dev_stats.json input_row run'),
                     src_ops if r else 'ops_dev_stats.json missing', 'not deployed; Q0.15 scale underflows on some rows' if r else 'unpriced'))
    r = _ops('engram', keep)
    rows.append(_row('engram', 'float row scale, RMS, sigmoid gate (x5v6_engram_real.h)',
                     'Q8.8 operands, sigmoid LUT (257 entries, h=1/8, Q0.16), Q16 out',
                     {'label': MEASURED, 'ops': r, 'unmeasured_parts': guest + ', integer RMS of h_norm/k_norm'} if r else
                     _unmeasured('ops_dev_stats.json engram run'),
                     src_ops if r else 'ops_dev_stats.json missing', 'not deployed' if r else 'unpriced'))

    # Sampler
    if dev:
        h = dev['head_sampler_block_s16']
        sb = {'label': MEASURED, 'observed_max_rank_abs_error': h['max_rank_abs_error'],
              'analytic_bound': sampler_bound(h['max_scale']), 'scale': h['max_scale'],
              'top1_changes': h['top1_changes'], 'vectors': h['vectors'], 'saturated': h['saturated'],
              'min_float_top2_margin': h['minimum_float_top2_margin'],
              'unmeasured_parts': 'guest Q6 equivalence, other windows'}
        src = 'dev_stats.json head_sampler_block_s16; bound = 169*scale/2 recomputed'
    else:
        sb, src = _unmeasured('dev_stats.json sampler run'), 'dev_stats.json missing'
    rows.append(_row('sampler', 'already integer ranking; only float is input logits (t75_sampler.c)',
                     'block-s16 logits (one pow2 scale per vector), existing int32/int64 selection', sb, src,
                     'not guest Q6'))

    # RoPE/residual/SwiGLU/head
    if hyb:
        t = hyb['teacher_forced']
        hb = {'label': MEASURED, 'scope': 'hybrid: these ops stay FLOAT; value is the error of the substituted components only',
              'hybrid_max_logit_abs_error': t['max_logit_abs_error'], 'top1_changes': t['raw_top1_changes'],
              'missing_measurement': 'fixed-point RoPE, residual, SwiGLU, final head with bounded accumulators and function tables'}
        src = 'hybrid_preserve_quality.json (does not substitute these ops)'
    else:
        hb, src = _unmeasured('hybrid_preserve_quality.json'), 'missing'
    rr = {g: _ops(g, keep) for g in ('rope', 'residual', 'swiglu', 'head')}
    if all(rr.values()):
        mb = {'label': MEASURED, 'ops': rr,
              'finding': 'Q8.8 saturates the residual stream and SwiGLU product/down_out; RoPE and head hold in Q8.8',
              'unmeasured_parts': guest + ', wider residual format not tried',
              'context_hybrid_substituted_only': hb}
        src = src_ops
    else:
        mb = {'label': UNMEAS, 'value': None,
              'missing_measurement': 'ops_dev_stats.json rope/residual/swiglu/head run', 'context': hb}
    rows.append(_row('rope_residual_swiglu_head', 'float (g3_rope.py, residual add, SwiGLU, head)',
                     'RoPE Q0.15 cos/sin Q8.8 q/k; residual Q8.8; silu LUT 257@h=1/8; head Q8.8 rank', mb, src,
                     'Q8.8 residual/SwiGLU rejected; not deployed' if all(rr.values()) else 'uncharacterized'))
    return {'labels': list(LABELS), 'checkpoint_sha256_prefix': (dev or {}).get('checkpoint_sha256', '')[:8],
            'scope': 'CPU host only; no SIM-TICK or MEASURED-PHYS numbers', 'rows': rows}


def main(argv=None):
    text = json.dumps(build(), indent=2, sort_keys=False) + '\n'
    path = Path(argv[0]) if argv else OUT
    path.write_text(text)
    print(path)


if __name__ == '__main__':
    main(sys.argv[1:])
