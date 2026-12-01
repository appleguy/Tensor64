#!/usr/bin/env python3
"""Lead-side price of precision fidelity for the Tick 8 MiB one-slot budget.

Bases are the v2 measured-link receipts (INTEGER byte counts read from
LINKED_P0_OPTIMIZATION_VERIFIED.json), not retyped prose:
  one_slot PI = 6,940,032 B/token, 645.835 ms/token, margin 165,184 B.
v2 charges the Mamba2 recurrent state at FP32 but the attention KV at FP16
and charges NO conv-ring bytes at all.

Source geometry (Pebble-10M config, 6x mamba2 + 2x full MHA, context 64):
  conv channels 1024 per mamba2 layer, d_conv 4 -> reference keeps 3 taps,
  published upstream cache keeps 4; KV 6 heads x 64 dim x 64 ctx, K and V.
Every number below is computed, asserted, and written to PRECISION_PRICE.json.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V2 = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/kernel-sim-v2')
V3 = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-slm-codesign-20261120/kernel-sim-v3')

# --- measured v2 link receipts -------------------------------------------------
v2 = json.loads((V2 / 'LINKED_P0_OPTIMIZATION_VERIFIED.json').read_text())
one = v2['same_scratch_guard_comparison']['one_slot']
two = v2['same_scratch_guard_comparison']['two_slot']
V2_ONE_PI = one['simulated_PI_bytes_per_token']
V2_ONE_MS = one['simulated_conservative_ms_per_token']
V2_ONE_MARGIN = one['linked_margin_after_extra_stack_B']
V2_TWO_PI = two['simulated_PI_bytes_per_token']
V2_TWO_MS = two['simulated_conservative_ms_per_token']
V2_TWO_MARGIN = two['linked_margin_after_extra_stack_B']
assert (V2_ONE_PI, V2_ONE_MS, V2_ONE_MARGIN) == (6940032, 645.835, 165184), 'v2 one-slot receipt changed'
assert (V2_TWO_PI, V2_TWO_MS, V2_TWO_MARGIN) == (7188864, 658.626, 151872), 'v2 two-slot receipt changed'

# --- source geometry ----------------------------------------------------------
MAMBA_LAYERS = 6
ATTN_LAYERS = 2
CONV_CHANNELS = 1024           # inner 768 + 2*d_state/ngroups term -> 1024 in the real tensor
D_CONV = 4
REF_TAPS = D_CONV - 1          # corrected reference keeps d_conv-1 history
KV_HEADS, KV_DIM, CONTEXT = 6, 64, 64
KV_ELEMS_PER_TENSOR = KV_HEADS * KV_DIM * CONTEXT

# --- the v2 budget's reserved (FP16) state ------------------------------------
BUDGET_CONV = MAMBA_LAYERS * CONV_CHANNELS * REF_TAPS * 2
BUDGET_KV = ATTN_LAYERS * KV_ELEMS_PER_TENSOR * 2 * 2   # K and V, 2 B each
BUDGET_RECURRENT = 6 * 768 * 128 * 4                    # v2 FP32 recurrent, unchanged
assert BUDGET_CONV == 36864 and BUDGET_KV == 196608 and BUDGET_RECURRENT == 2359296

def conv_bytes(taps: int, width: int) -> int:
    return MAMBA_LAYERS * CONV_CHANNELS * taps * width

def kv_bytes(width: int) -> int:
    return ATTN_LAYERS * KV_ELEMS_PER_TENSOR * 2 * width

CONV_REF_FP32 = conv_bytes(REF_TAPS, 4)      # 73728
CONV_UPSTREAM_FP32 = conv_bytes(D_CONV, 4)   # 98304
KV_FP32 = kv_bytes(4)                        # 393216
assert (CONV_REF_FP32, CONV_UPSTREAM_FP32, KV_FP32) == (73728, 98304, 393216)

# --- tiers: (name, conv bytes, kv bytes, note) --------------------------------
tiers = [
    ('T0-v2-budget', BUDGET_CONV, BUDGET_KV,
     'FP16 3-tap conv ring and FP16 KV; conv ring also uncharged in v2 PI'),
    ('T1-source-reference', CONV_REF_FP32, KV_FP32,
     'corrected CPU reference: FP32 3-tap ring + FP32 KV cache'),
    ('T2-upstream-official', CONV_UPSTREAM_FP32, KV_FP32,
     'published upstream Mamba2 cache: FP32 4-tap ring + FP32 KV'),
    ('T3-mixed-fp16-kv', CONV_UPSTREAM_FP32, BUDGET_KV,
     'upstream FP32 ring, compressed FP16 KV (precision not yet measured)'),
    ('T4-packed12-kv', CONV_REF_FP32, ATTN_LAYERS * KV_ELEMS_PER_TENSOR * 2 * 3 // 2,
     'reference FP32 ring, 12-bit packed KV (analytic packing, unmeasured)'),
]

rows = []
for name, conv_b, kv_b, note in tiers:
    d_conv = conv_b - BUDGET_CONV
    d_kv = kv_b - BUDGET_KV
    d_state = d_conv + d_kv
    margin = V2_ONE_MARGIN - d_state
    # v2 charges KV at FP16 per attention layer but no conv bytes at all.
    pi = V2_ONE_PI + (kv_b - BUDGET_KV) + conv_b
    rows.append({
        'tier': name,
        'conv_history_B': conv_b,
        'attention_kv_B': kv_b,
        'delta_vs_v2_budget_B': d_state,
        'one_slot_linked_margin_B': margin,
        'fits_8MiB': margin >= 0,
        'PI_bytes_per_token': pi,
        'PI_MB_per_token': round(pi / 1e6, 4),
        'PI_delta_vs_v2_pct': round(100.0 * (pi - V2_ONE_PI) / V2_ONE_PI, 3),
        'note': note,
    })

# PI service time at the v2 modelled PI rate (CP0 46.875 MHz, 2.4078 ticks/byte).
CP0_HZ = 46_875_000
TICKS_PER_BYTE = 2.4078
SECONDS_PER_BYTE = TICKS_PER_BYTE / CP0_HZ
for r in rows:
    extra = r['PI_bytes_per_token'] - V2_ONE_PI
    r['modelled_PI_seconds_per_byte'] = SECONDS_PER_BYTE
    r['added_PI_ms_per_token'] = round(extra * SECONDS_PER_BYTE * 1000, 3)

# Sensitivity of the PI stage to the modelling rate (source-matched band is a
# documented modelling choice, not a measurement): +/-10% PI rate.
band = []
for factor in (0.9, 1.0, 1.1):
    band.append({
        'pi_rate_factor': factor,
        'T2_extra_PI_ms_per_token': round((rows[2]['PI_bytes_per_token'] - V2_ONE_PI)
                                          * SECONDS_PER_BYTE / factor * 1000, 3),
    })

remediation = []
stage_slot = 262144
remediation.append({'option': 'drop to one staging slot already assumed in the one-slot link',
                    'frees_B': 0, 'note': 'v2 one-slot receipt already charges a single 256 KiB slot'})
remediation.append({'option': 'drop the float32 conv ring back to 3-tap FP16',
                    'frees_B': CONV_UPSTREAM_FP32 - BUDGET_CONV,
                    'note': 'only legal if the ring is shown to hold 7-bit-exact history'})
remediation.append({'option': 'keep KV at FP16 under a measured drift bound',
                    'frees_B': KV_FP32 - BUDGET_KV,
                    'note': 'T3: needs the INC-3 drift receipt before this is a claim'})
remediation.append({'option': 'pack KV to 12 bits with block scales',
                    'frees_B': KV_FP32 - ATTN_LAYERS * KV_ELEMS_PER_TENSOR * 2 * 3 // 2,
                    'note': 'analytic packing only; no measured drift'})
remediation.append({'option': 'compress the FP32 Mamba2 recurrent state to FP16',
                    'frees_B': BUDGET_RECURRENT // 2,
                    'note': 'largest lever, highest measured-drift risk (INC-3)'})

out = {
    'schema': 't64.precision.price.v1',
    'evidence_class': 'HOST-STATIC arithmetic on measured-link receipts + source geometry',
    'not': 'no N64 console, no linked-ELF re-run here; PI seconds are the v2 model, not a capture',
    'v2_one_slot': {'PI_bytes_per_token': V2_ONE_PI, 'ms_per_token': V2_ONE_MS,
                    'linked_margin_B': V2_ONE_MARGIN},
    'budget_reserved': {'conv_history_B': BUDGET_CONV, 'attention_kv_B': BUDGET_KV,
                        'recurrent_FP32_B': BUDGET_RECURRENT},
    'tiers': rows,
    'pi_rate_band': band,
    'remediation': remediation,
    'verdict': {
        'free_165184B_is_precision_conditional': True,
        'T1_margin_B': rows[0 + 1]['one_slot_linked_margin_B'],
        'T2_margin_B': rows[2]['one_slot_linked_margin_B'],
        'cheapest_legal_fit': 'T3 (upstream FP32 ring + FP16 KV) until INC-3 measures FP32 KV drift',
    },
}
(ROOT / 'PRECISION_PRICE.json').write_text(json.dumps(out, indent=2) + '\n')
for r in rows:
    print(f"{r['tier']:22} conv {r['conv_history_B']:>6} kv {r['attention_kv_B']:>6} "
          f"delta {r['delta_vs_v2_budget_B']:>+7} margin {r['one_slot_linked_margin_B']:>+7} "
          f"fit {str(r['fits_8MiB']):5} PI {r['PI_MB_per_token']:.4f}MB "
          f"+{r['added_PI_ms_per_token']:.3f}ms")
print('band', json.dumps(band))
