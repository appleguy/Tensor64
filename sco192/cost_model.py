"""SCO-193, directory SCO-192: UNCLEAN / ANALYTIC CPU-only phase-0 screen.

Read-only inputs; outputs only beside this file. No model/data loading or inference.
Run with the assignment's t64-predictor-fitter-20261026/bin/python.
This is accounting and sensitivity analysis, NOT a fit or speed certification.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
W = OUT.parent
R = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
D, N, P, G, K = 512, 64, 64, 1, 4
PHYSICAL, RESERVE = 8 * 1024**2, 1024**2
LIMIT = PHYSICAL - RESERVE
COUNT_HZ, Q6_TICKS, TILE_MACS = 46_875_000, 12_474, 32 * 512
RATES = {'stock': 5_270_000, 'geometry_production': 14_800_000,
         'fast_owner_hardware_scenario': 19_460_000}
Q6_SEC_PER_MAC = Q6_TICKS / COUNT_HZ / TILE_MACS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def align(n, a=16):
    return (n + a - 1) // a * a


def matrix_bytes(params):
    assert params % 512 == 0
    return params // 2 + params // 512 * 2


def mamba(e):
    inner = e * D
    heads = inner // P
    conv_dim = inner + 2 * G * N
    linear = D * (2 * inner + 2 * G * N + heads) + D * inner
    conv = K * conv_dim
    # Proposal only: linear ABI matches baseline tiles. Depthwise convolution
    # uses 4 INT4 taps + one FP16 scale per channel, aligned as its own tensor.
    linear_b = matrix_bytes(linear)
    conv_b = align(conv // 2 + 2 * conv_dim)
    # Explicit scalar choices: FP16 conv bias and gated norm; FP32 A/dt/D.
    scalars_b = align(2 * (conv_dim + inner) + 4 * 3 * heads)
    raw_state = 2 * inner * N + 2 * K * conv_dim
    # Per-head FP32 recurrent scales, per-channel FP32 convolution scales.
    # All quantization formats and container headers remain unimplemented.
    state_metadata = align(4 * heads + 4 * conv_dim)
    return dict(expansion=e, heads=heads, head_width=P, state_width=N,
                groups=G, conv_width=K, inner=inner, conv_channels=conv_dim,
                linear_macs=linear, conv_macs=conv,
                raw_int4_payload_bytes=(linear + conv) // 2,
                linear_tile_bytes=linear_b, conv_packed_bytes=conv_b,
                scalar_bytes=scalars_b, stored_mixer_bytes=linear_b+conv_b+scalars_b,
                recurrent_int16_bytes=2*inner*N, conv_ring_int16_bytes=2*K*conv_dim,
                raw_state16_bytes=raw_state, state_metadata_bytes=state_metadata,
                planned_state16_bytes=raw_state+state_metadata,
                planned_state32_bytes=4*inner*N + 2*K*conv_dim + state_metadata,
                scan_multiplications=3*inner*N+inner,
                scan_additions=2*inner*N-inner,
                scan_skip_multiplications=inner, scan_skip_additions=inner,
                scan_decay_extra_multiplications=heads, scan_dt_bias_additions=heads,
                softplus_and_exp_each=heads,
                recurrent_state_read_write_bytes_per_invocation=4*inner*N,
                scan_seconds=None, deployment_format='ANALYTIC_PROPOSAL_NOT_EXPORTED')


def main():
    candidates = json.loads((W/'strict_rdram_candidates.json').read_text())
    retained = json.loads((W/candidates['retained_exporter_manifest']).read_text())
    old_output = json.loads((W/'strict_rdram_ledger_output.json').read_text())
    strict = runpy.run_path(str(W/'strict_rdram_ledger.py'))
    reproduced = strict['run'](candidates, R, retained)
    assert reproduced['scenario_rows'] == old_output['scenario_rows']
    assert reproduced['candidate_config_check']['status'] == 'CONFIG_FIELDS_MATCH_PIN_NOT_RUNTIME'
    cfg = json.loads((R/candidates['candidate_config']['path']).read_text())
    assert cfg['use_moe'] and cfg['engram_v2'] and not cfg['use_engram']
    assert (cfg['n_groups'], cfg['n_physical_layers'], cfg['loops']) == (5, 2, 2)
    assert cfg['kv_share_loops'] is True
    assert sha(R/candidates['candidate_config']['path']) == retained['config_sha256']
    attn_params = 2*D*D + 2*D*128
    attn_b = matrix_bytes(attn_params)
    core_b = attn_b + matrix_bytes(3*D*cfg['shared_ffn_hidden'])
    expert_b = matrix_bytes(3*D*cfg['expert_ffn_hidden'])
    head_b = matrix_bytes(128*(D+cfg['vocab_size']))
    assert (attn_b, core_b, expert_b, head_b) == (330240, 875136, 495360, 1089792)
    assert sum(g['charged_blob_bytes'] for g in retained['groups']) == 491693408
    # Faithfully reproduce the best source proxy. Never add the independently
    # tabulated partial floors to this aggregate physical-stand-in anchor.
    source = candidates['scenario_model']
    best256 = next(x for x in reproduced['scenario_rows'] if
                   x['context_tokens'] == 256 and x['head_placement'] == 'streamed'
                   and x['expert_buffer_policy'] == 'single')
    assert best256['known_lower_bound_bytes'] == 7966616
    baseline_pi = source['pi_weight_bytes_streamed_head_per_token_analytic']
    baseline_mat = (10*(attn_params + 2*D*D)  # loop 2 reuses K/V
                    + 20*3*D*cfg['shared_ffn_hidden']
                    + 20*3*D*cfg['expert_ffn_hidden']
                    + 128*(D+cfg['vocab_size']) + 2*D*512)
    mixers = {e: mamba(e) for e in (1, 2)}
    rows, policies, literal = [], [], []

    def row(e, replaced_blocks, context, name):
        m = mixers[e] if e else None
        kv = (10-replaced_blocks)*context*272
        # Distinct temporal histories for each recurrent loop. Sharing the
        # weights does not make two recurrent histories interchangeable.
        recurrent_copies = 2 * replaced_blocks
        ssm = recurrent_copies*m['planned_state16_bytes'] if m else 0
        state = kv+ssm
        delta_w = replaced_blocks*(m['stored_mixer_bytes']-attn_b) if m else 0
        delta_state = state-10*context*272
        # Three max-size core staging slabs, per current partial inventory.
        # This is a planning upper provisioning choice, not a peak-live trace.
        slab_growth = 3*max(0, m['stored_mixer_bytes']-attn_b) if m else 0
        proxy_base = best256['known_lower_bound_bytes'] + 10*(context-256)*272
        optimistic = proxy_base+delta_state  # zero staging growth: lower screen
        planned = optimistic+slab_growth
        partial_terms = dict(three_core_slabs=3*core_b+slab_growth,
                             two_expert_slabs=2*expert_b,
                             resident_head=head_b, temporal_state=state,
                             engram_projections=264192)
        # Scalar baseline deploy bytes are unresolved. New mixer scalars have
        # already been included in stored_mixer_bytes; all other omissions stay.
        pi = baseline_pi+delta_w
        mat = baseline_mat + (replaced_blocks*(2*m['linear_macs']-
                                              (attn_params+2*D*D)) if m else 0)
        q6 = mat*Q6_SEC_PER_MAC
        qkav = (10-replaced_blocks)*2*2*context*D
        return dict(label='ANALYTIC / UNCLEAN', arm=name, expansion=e,
                    replaced_unique_blocks=replaced_blocks, context=context,
                    kv_bytes=kv, recurrent_copies=recurrent_copies,
                    ssm_state_bytes=ssm, temporal_state_bytes=state,
                    state32_temporal_bytes=(kv+recurrent_copies*m['planned_state32_bytes']) if m else kv,
                    partial_resident_terms=partial_terms,
                    partial_resident_bytes=sum(partial_terms.values()),
                    optimistic_proxy_peak_bytes=optimistic,
                    planned_proxy_peak_bytes=planned,
                    core_staging_growth_bytes=slab_growth,
                    reserve_gate_margin_bytes=LIMIT-planned,
                    strict_margin_bytes=candidates['strict_budget_bytes']-planned,
                    physical_free_bytes=PHYSICAL-planned,
                    minimum_saving_for_reserve_even_zero_staging_growth_bytes=max(0,optimistic-LIMIT),
                    streamed_weight_bytes_per_token=pi,
                    resident_head_streamed_weight_bytes_per_token=pi-head_b,
                    no_loop_weight_reuse_bytes_per_token=pi+10*(core_b+expert_b)+delta_w,
                    cartridge_row_payload_bytes=source['cartridge_backing_bytes_analytic']+delta_w,
                    sd_backing_bytes=source['sd_backing_bytes_analytic'],
                    sd_sector_request_bytes_per_token=4096,
                    matrix_macs_per_token=mat, qk_av_macs_per_token=qkav,
                    q6_matrix_proxy_seconds=q6,
                    q6_attention_mac_transfer_proxy_seconds=qkav*Q6_SEC_PER_MAC,
                    scan_multiplications_per_token=recurrent_copies*m['scan_multiplications'] if m else 0,
                    scan_additions_per_token=recurrent_copies*m['scan_additions'] if m else 0,
                    scan_state_rw_bytes_per_token=recurrent_copies*m['recurrent_state_read_write_bytes_per_invocation'] if m else 0,
                    scan_seconds=None if m else 0,
                    conv_macs_per_token=recurrent_copies*m['conv_macs'] if m else 0,
                    pi_seconds={n:pi/b for n,b in RATES.items()},
                    fast_pi_only_margin_seconds=.8-pi/RATES['fast_owner_hardware_scenario'],
                    ideal_overlap_proxy_seconds=max(pi/RATES['fast_owner_hardware_scenario'],q6),
                    serial_pi_matrix_proxy_seconds=pi/RATES['fast_owner_hardware_scenario']+q6,
                    complete_token_seconds=None,
                    status='FAIL_TO_ESTABLISH_CONDITION_C; INCOMPLETE_UNVALIDATED_LEDGER')

    for e,k in [(0,0)]+[(e,k) for e in (1,2) for k in (1,2,4)]:
        for t in (256,512,1024):
            name='Arch A' if not k else f'e{e}: replace {k}/5 two-block groups'
            r=row(e,2*k,t,name)
            rows.append(r)
            # All original head/buffer policies, without hiding a policy change.
            for h in ('streamed','resident'):
                for b in ('single','double'):
                    peak=r['planned_proxy_peak_bytes']+(head_b if h=='resident' else 0)+(expert_b if b=='double' else 0)
                    policies.append(dict(arm=name, context=t, head=h, expert_buffer=b,
                                         proxy_peak_bytes=peak, reserve_margin_bytes=LIMIT-peak))
            if k:
                literal.append(row(e,k,t,f'e{e}: literal {k} individual blocks (sensitivity only)'))
    # Independent arithmetic boundaries and monotonicity. These checks are
    # targeted at the decisions, not a claim to validate any model/kernel.
    assert mixers[1]['raw_int4_payload_bytes'] == 429312
    assert mixers[1]['raw_state16_bytes'] == 70656
    assert mixers[2]['raw_int4_payload_bytes'] == 825600
    assert mixers[2]['raw_state16_bytes'] == 140288
    assert all(r['reserve_gate_margin_bytes'] < 0 for r in rows)
    assert all(r['optimistic_proxy_peak_bytes'] > LIMIT for r in rows+literal)
    assert all(r['q6_matrix_proxy_seconds'] > .8 for r in rows+literal)
    assert rows[0]['temporal_state_bytes'] == 696320
    assert all(r['ssm_state_bytes']==rows[i-i%3]['ssm_state_bytes'] for i,r in enumerate(rows))
    inputs = [W/'strict_rdram_ledger.py', W/'strict_rdram_candidates.json',
              W/'strict_rdram_ledger_output.json', W/'sco133/retained_exporter_manifest.json',
              W/'sco133/report.md', W/'sco157_audit/report.md',
              W/'sco142/lead_decision.md', W/'sco142/report.md',
              W/'sco142/cost_model.py', W/'sco142/cost_ledger.json']
    rels = ['experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json',
            'experiments/t64_quality/t64cs_hybrid.py',
            'experiments/t64_quality/export_tile_bits_v1.py',
            'benchmarks/n64/rsp_multipos_i4_probe/RESULT.md',
            'benchmarks/n64/rsp_multipos_i4_probe/main_q6.c',
            'benchmarks/n64/rdram_geometry_probe/main.c',
            'benchmarks/n64/rsp/rsp_mamba_scan.S',
            'docs/research_notes/2026-10-29_rdram_stock_baseline_v1.md',
            'docs/research_notes/2026-10-29_rdram_geometry_expansion_v1.md',
            'docs/research_notes/2026-10-24_fast_pi_soak_v1.md',
            'docs/research_notes/2026-10-24_mamba2_scan_state_precision_v1.md',
            'experiments/mamba2_scan_precision_v1/trained_checkpoint_oracle.py',
            'experiments/mamba2_scan_precision_v1/trained_checkpoint_result_v1.json']
    inputs += [R/p for p in rels]
    manifest={str(p):dict(sha256=sha(p), bytes=p.stat().st_size) for p in inputs}
    lineage=dict(canonical_head_observed=subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),
                 workspace_head_before_commit=subprocess.check_output(['git','-C',str(W),'rev-parse','HEAD'],text=True).strip(),
                 warning='Shared trees may be dirty; file SHA-256, not HEAD alone, pins the inspected bytes.',
                 mamba_shape_reference='https://github.com/state-spaces/mamba/blob/v2.2.2/mamba_ssm/modules/mamba2.py',
                 trained_oracle_identity='AntonV/mamba2-130m-hf conversion; source result does not pin checkpoint revision or weight hash; not e1/N64 Tensor64 evidence')
    residuals = ['UNCLEAN: no leakage certification; no clean-data claim; lockbox untouched.',
                 'No independent review. No candidate linked runtime, asset ABI or peak-live trace.',
                 'Physical A2 stand-in proxy is not a measured Arch-A allocation.',
                 '36 baseline tensors lack deployed serialization; placement/headers/alignment/scratch unresolved.',
                 'Mamba packing and state-scale ABI assumed, not exporter output.',
                 'Q6 MAC-rate transfer across shapes is unvalidated and cannot certify token time.',
                 'Nominal Count frequency uncalibrated; PI rungs workload/unit-specific.',
                 'Existing scan overlay source is experimental; no measured or validated e1 hybrid scan service time.',
                 'No Tensor64 quality, speed or fit claim. No GPU/training/teacher/console/spend/download performed.']
    ledger=dict(schema='tensor64.sco193.phase0.v1',label='ANALYTIC / HOST source inspection / UNCLEAN',
                residuals=residuals, lineage=lineage, input_manifest=manifest,
                constants=dict(physical_bytes=PHYSICAL,reserve_bytes=RESERVE,reserve_peak_limit_bytes=LIMIT,
                               strict_budget_bytes=candidates['strict_budget_bytes'],
                               q6_ticks=Q6_TICKS,q6_nominal_count_hz=COUNT_HZ,q6_tile_macs=TILE_MACS,
                               pi_rates_decimal_bytes_per_second=RATES),
                assumptions=dict(primary_replacement='one position = one of five groups, replaces both physical mixers',
                                 ssm_temporal_state='two independent loop histories per replaced physical block',
                                 attention_temporal_state='one loop-shared KV history per unique block, INT8 plus FP32 scales',
                                 stream_reuse='all block/expert weights loaded once per token and reused for both loops',
                                 peak='best streamed-head single-expert source proxy, plus new state and three max-sized slab growth',
                                 times='unvalidated Q6 useful-MAC proportional proxy; all other service terms unknown'),
                mamba_mixers=mixers, rows=rows, all_head_buffer_policy_rows=policies,
                literal_individual_block_sensitivity=literal,
                original_ledger_reproduction='scenario rows exactly equal retained strict output',
                verification='shape anchors, original ledger reproduction, all arms fail reserve even zero slab growth; Q6 proxy exceeds .8; no inference/kernel validation')
    (OUT/'cost_ledger.json').write_text(json.dumps(ledger,indent=2,sort_keys=True)+'\n')
    fields=['arm','context','temporal_state_bytes','partial_resident_bytes',
            'optimistic_proxy_peak_bytes','planned_proxy_peak_bytes','reserve_gate_margin_bytes',
            'streamed_weight_bytes_per_token','q6_matrix_proxy_seconds','fast_pi_only_margin_seconds']
    s=io.StringIO(); writer=csv.DictWriter(s,fieldnames=fields,lineterminator='\n'); writer.writeheader()
    writer.writerows({k:r[k] for k in fields} for r in rows)
    (OUT/'ledger.csv').write_text(s.getvalue())
    tables=[]
    tables.append('| ANALYTIC arm | Context | KV + recurrent/ring/scales B | Partial resident B | Proxy peak B | Margin to 1 MiB reserve B | PI weight B/token |')
    tables.append('|---|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        tables.append(f"| {r['arm']} | {r['context']} | {r['temporal_state_bytes']:,} | {r['partial_resident_bytes']:,} | {r['planned_proxy_peak_bytes']:,} | {r['reserve_gate_margin_bytes']:+,} | {r['streamed_weight_bytes_per_token']:,} |")
    tables+=['','| ANALYTIC ctx256 arm | Stock PI s | Production PI s | Fast PI s | Q6 matrix proxy s | Ideal PI/matrix overlap proxy s | Serial PI + matrix proxy s |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows[::3]:
        pi=list(r['pi_seconds'].values())
        tables.append(f"| {r['arm']} | {pi[0]:.6f} | {pi[1]:.6f} | {pi[2]:.6f} | {r['q6_matrix_proxy_seconds']:.6f} | {r['ideal_overlap_proxy_seconds']:.6f} | {r['serial_pi_matrix_proxy_seconds']:.6f} |")
    (OUT/'tables.md').write_text('\n'.join(tables)+'\n')
    print(json.dumps(dict(label='HOST arithmetic verification only',rows=len(rows),
                          original_ledger_reproduced=True,reserve_limit=LIMIT,
                          ctx256_rows=[{k:r[k] for k in fields} for r in rows[::3]]),indent=2))


if __name__ == '__main__':
    main()
