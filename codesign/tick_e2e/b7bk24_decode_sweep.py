"""b-7bk.24 step 1: price bitpack-only vs pipelined RSP decode on the measured 524 Q4 body.

Run: python -m codesign.tick_e2e.b7bk24_decode_sweep  (needs simpy, jsonschema, pyyaml)
Decode extra ticks are applied per streamed tile-group on the RSP resource; PI streaming of the
next group overlaps through Tick's ring, so a pipelined decoder is just a small decode_extra.
"""
import json
from dataclasses import replace
from .analyze_path_2toks import (Scenario, make_context, run_scenario, PAIRED_BODY_TICKS,
                                 LEGACY_PAIRED_BODY_TICKS)

MEASURED_LL, MEASURED_Q3 = 51200, 40800   # serial decode over Q4 body, per tile-group
STRIPE_SETUP = (7500, 9800)               # per 32-row stripe = 16 tile-groups
Q3 = dict(attention_bits=3, shared_bits=3, expert_bits=3)
LL = dict(traffic_factor='2/3', encoded_ring=True, resident_budget_bytes=524288, decode_scratch_bytes=8192)
FAST = dict(pi_slope='5/6')


def run(ctx, name, **kw):
    kw = {'group_ticks': PAIRED_BODY_TICKS, **FAST, **kw}
    r = run_scenario(ctx, Scenario(name, name, **kw))
    return dict(name=name, ms=r['cadence_ms'], pi_bytes=r['traffic']['transferred_bytes'],
                load=r['resource_load_ms_per_token'])


def breakeven(ctx, ref_ms, base):
    lo, hi = 0, 200000
    if run(ctx, 'x', **base, decode_extra_group_ticks=0)['ms'] > ref_ms:
        return None
    while hi - lo > 8:
        mid = (lo + hi) // 2
        if run(ctx, 'x', **base, decode_extra_group_ticks=mid)['ms'] <= ref_ms:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    ctx = make_context(2)
    rows = [run(ctx, 'raw_int4_524')]
    rows.append(run(ctx, 'raw_int4_legacy435', group_ticks=LEGACY_PAIRED_BODY_TICKS))
    ref = rows[0]['ms']
    for s in STRIPE_SETUP:
        rows.append(run(ctx, f'raw_int4_524_plus_stripe_setup{s}', group_ticks=PAIRED_BODY_TICKS + s // 16))
    for frac, u in (('0', 0), ('0.5x', 262), ('1x', 524), ('2x', 1048)):
        rows.append(run(ctx, f'bitpack_int3_unpack{frac}body', group_ticks=PAIRED_BODY_TICKS + u, **Q3))
    rows.append(run(ctx, 'bitpack_int3_unpack1x_stripe9800', group_ticks=PAIRED_BODY_TICKS + 524 + 9800 // 16, **Q3))
    for tag, meas, base in (('ll', MEASURED_LL, LL), ('q3', MEASURED_Q3, Q3)):
        for div in (1, 3, 10, 100):
            rows.append(run(ctx, f'rsp_{tag}_decode_div{div}', decode_extra_group_ticks=meas // div, **base) |
                        dict(decode_extra=meas // div))
    be = {}
    for tag, base in (('ll', LL), ('q3', Q3)):
        be[tag] = breakeven(ctx, ref, base)
        be[tag + '_vs_bitpack_int3_unpack1x'] = breakeven(
            ctx, [r for r in rows if r['name'] == 'bitpack_int3_unpack1xbody'][0]['ms'], base)
    out = dict(ref_raw_int4_ms=ref, breakeven_decode_ticks_per_group=be, rows=rows)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
