#!/usr/bin/env python3
"""Finish the 25M resident-state probe: assemble the receipt and add the path check.

The variant sweep (identity + 6 narrowing configs) already completed and is cached
in PEBBLE25_STATE_PRECISION.partial.json. Re-decoding it would cost ~10 min of CPU
for an identical result, so this reads the cached sweep and only computes the one
thing that was cut off: how much full-span and token-by-token FP32 differ on this
model at all. That number is the scale any state-rounding effect must be read
against -- it is the noise floor of the measurement instrument itself.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

WS = Path(__file__).resolve().parent
SRC = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121')
sys.path.insert(0, str(SRC))

import torch                                    # noqa: E402
import pebble25_mixed_quant as h                # noqa: E402

torch.set_num_threads(4)


def kl_rows(a, b):
    a = a.to(torch.float64); b = b.to(torch.float64)
    lp = torch.nn.functional.log_softmax(a, dim=-1)
    lq = torch.nn.functional.log_softmax(b, dim=-1)
    kl = ((lp.exp() * (lp - lq)).sum(-1) / math.log(2))
    return kl.tolist(), (a.argmax(-1) == b.argmax(-1)).tolist(), bool(torch.equal(a, b))


def main():
    partial = json.loads((WS / 'PEBBLE25_STATE_PRECISION.partial.json').read_text())
    model, tok, cfg = h.model_load()
    cases = h.teacher_cases(model, tok, h.CALIBRATION + h.EVALUATION)
    h.reference_logits(model, cases)

    kl, same, bitwise, max_rel = [], [], [], []
    for case in cases:
        s_i, n = case['start_index'], h.MAX_NEW
        with torch.inference_mode():
            out, _ = model(case['input_tokens'])
            cache, outs = None, []
            for i, tid in enumerate(case['full_tokens']):
                lg, cache = model(torch.tensor([[tid]], dtype=torch.long), cache=cache,
                                  position_ids=torch.tensor([[i]]))
                outs.append(lg[0, -1].clone())
        inc = torch.stack(outs)
        k, sm, bw = kl_rows(case['target_logits'], inc[s_i:s_i + n])
        kl += k; same += sm; bitwise.append(bw)
        a = case['target_logits'].to(torch.float64)
        b = inc[s_i:s_i + n].to(torch.float64)
        max_rel.append(float((a - b).abs().amax() / a.abs().amax().clamp(min=1e-8)))

    path_check = dict(
        mean_KL_bits=float(sum(kl) / len(kl)), max_KL_bits=float(max(kl)),
        argmax_match_rate=float(sum(same) / len(same)),
        max_rel_logits=float(max(max_rel)), bitwise_equal=bool(all(bitwise)),
        positions=len(kl),
    )

    out = dict(
        schema='t64.pebble25.resident-state-precision-probe.v1',
        checkpoint_sha256=h.SHA, revision=h.PIN, context=128,
        decode_path='one token at a time with carried cache (device-faithful)',
        evidence_class='HOST-CPU teacher-forced KL on the Web lane predeclared prompts; '
                       'NOT an N64/RSP execution and NOT a held-out quality panel',
        prompts=dict(calibration=len(h.CALIBRATION), evaluation=len(h.EVALUATION),
                     new_tokens_per_prompt=h.MAX_NEW,
                     eval_positions=len(h.EVALUATION) * h.MAX_NEW,
                     all_positions=len(cases) * h.MAX_NEW),
        variants=partial,
        fullspan_vs_incremental_fp32=path_check,
        weight_fidelity_anchors_from_web_lane=dict(
            W8_gptq_mean_KL=0.00058812, W6_gptq_mean_KL=0.00888307,
            W4_gptq_mean_KL=0.16488061, frozen_gate_mean_KL=1e-6),
        pi_value_of_state_narrowing_from_frontier=dict(
            ssm_fp16_seconds_saved_at_W6=0.095467, ssm_fp16_pct_at_W6=-9.84,
            kv_int8_seconds_saved_at_W6=0.032239, conv_fp16_seconds_saved_at_W6=0.007653,
            note='KVs were probed at fp16, not int8; the int8 KV row of the frontier is '
                 'unpriced numerically.'),
    )
    (WS / 'PEBBLE25_STATE_PRECISION.json').write_text(json.dumps(out, indent=2) + '\n')

    print(f"path check (FP32 full-span vs FP32 token-by-token): "
          f"meanKL {path_check['mean_KL_bits']:.4g}  max {path_check['max_KL_bits']:.4g}  "
          f"argmax {path_check['argmax_match_rate']:.4f}  bitwise {path_check['bitwise_equal']}")
    print('variant table (evaluation prompts, 48 positions):')
    for label, r in partial.items():
        e = r['evaluation']
        print(f"  {label:20s} meanKL {e['mean_KL_bits']:.6g}  maxKL {e['max_KL_bits']:.6g}  "
              f"argmax {e['argmax_match_rate']:.4f}  bitwise {e['bitwise_equal']}")
    return out


if __name__ == '__main__':
    main()
