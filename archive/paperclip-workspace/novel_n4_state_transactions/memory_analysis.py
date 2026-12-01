#!/usr/bin/env python3
"""ANALYTIC byte projections, not whole-model fit or N64 timing."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')


def main():
    path = ROOT / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
    c = json.loads(path.read_text())
    ledger_path = HERE.parent / 'strict_rdram_candidates.json'
    ledger = json.loads(ledger_path.read_text())
    owners = c['n_groups'] * c['n_physical_layers']
    if not c['kv_share_loops']:
        owners = sum(c['loops_per_group']) * c['n_physical_layers']
    values = 2 * owners * c['n_kv_heads'] * c['head_dim']
    scale_count = 2 * owners * c['n_kv_heads']
    rows = []
    for width in (1, 2, 4, 8):
        for name, value_bytes, scale_bytes in [('FP32_HOST', 4, 0),
                                             ('FP16_HYPOTHESIS', 2, 0),
                                             ('INT8_PLUS_FP32_HEAD_SCALE_HYPOTHESIS', 1, 4)]:
            one_position = values * value_bytes + scale_count * scale_bytes
            # Target + same-geometry synthetic draft, each with 3 cloned ring pairs
            # alive during repair; the original committed rings are additional.
            rows.append(dict(M=width, representation=name,
                one_lane_ring_256_bytes=256 * one_position,
                both_lanes_snapshot_ring_bytes=2 * 256 * one_position,
                both_lanes_candidate_KV_delta_bytes=2 * width * one_position,
                repair_peak_extra_ring_and_candidate_KV_only_bytes=
                    6 * 256 * one_position + 2 * (width + 1) * one_position,
                one_lane_append_overlay_KV_only_bytes=width * one_position,
                one_lane_inplace_undo_KV_only_bytes=width * one_position))
    floor = ledger['next_candidate_discriminator']
    output = dict(claim_class='ANALYTIC_UNCLEAN',
        config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ledger_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
        kv_owners=owners, values_per_position=values,
        strict_budget_bytes=ledger['strict_budget_bytes'],
        supplied_256_context_scenario_known_lower_bound_bytes=floor['known_lower_bound_bytes'],
        scenario_margin_before_unresolved_bytes=ledger['strict_budget_bytes'] - floor['known_lower_bound_bytes'],
        candidate_proven_spare_live_memory_bytes=None,
        buffering_policy_verdict='REJECT_FULL_SNAPSHOT_POLICY_FOR_STRICT_TIER',
        fit_verdict='NO_PROVEN_FIT; scenario lower bound is already over budget',
        rows=rows,
        exclusions=['last/candidate logits, early/final hidden, route/gate tensors, Engram history and IDs',
                    'cache ownership tags, allocator headers, alignment, Python overhead',
                    'model weights, scratch, code, stack, framebuffer, tokenizer',
                    'a real draft geometry and its deployment numerical ABI'],
        limits=['INT8 + per-head FP32 scales is borrowed only as an explicit legacy-simulator hypothesis, '
                'not an N1-certified full-student cache ABI',
                'overlay/undo figures are KV-only arithmetic, not tested alternative transaction policies',
                'no positive spare memory is proven; do not interpret a smaller journal as a fit',
                'snapshot-policy extra FP32 ring payload alone exceeds the entire strict budget',
                'no HOST seconds are N64 timing'])
    (HERE / 'memory-analysis.json').write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
