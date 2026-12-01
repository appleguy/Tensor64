#!/usr/bin/env python3
"""Pebble-25M @128: PI frontier over resident-precision and bit-width choices.

Reuses the Web lane's own roofline module (read-only import) so every byte is
their accounting, not a parallel re-derivation. First asserts that importing it
reproduces their three recorded floors bit-exactly; then varies only the
resident dtypes (SSM state / KV / conv ring) and the code bit width.

Not a measurement. PI-only bytes over the inherited 19.468 MB/s prior.
Takes no hardware lease and touches no canonical repo.
"""
from __future__ import annotations
import importlib.util, json, math, sys
from pathlib import Path

SRC = Path('/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121')
ROOFLINE = SRC / 'pebble25_128_roofline.py'
RECORDED = SRC / 'PEBBLE25_128_PI_FLOOR.json'
OUT = Path(__file__).resolve().parent


def load_roofline():
    spec = importlib.util.spec_from_file_location('p25roofline', ROOFLINE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['p25roofline'] = mod
    spec.loader.exec_module(mod)
    return mod


SSM_BPW = {'fp32': 4, 'fp16': 2}
KV_BPW = {'fp16': 2, 'int8': 1}
CONV_BPW = {'fp32': 4, 'fp16': 2}


def main():
    mod = load_roofline()
    hdr, cfg = mod.source()
    names, controls = mod.tensor_classification(hdr)

    h = cfg['hidden_size']; heads = cfg['num_attention_heads']; hd = h // heads
    inner = int(h * cfg['mamba2']['expand'])
    state = cfg['mamba2']['d_state']; dconv = cfg['mamba2']['d_conv']
    ssm_layers, attn_layers = 6, 2
    conv_channels = inner + 2 * state
    controls_B = sum(math.prod(v['shape']) * 4 for v in controls.values())
    guards = (mod.RUNTIME_SCRATCH + mod.STAGE + mod.LINKED_OVERHEAD_PRIOR +
              mod.EXTRA_STACK + mod.EXTRA_SAFETY)

    def resident(ssm, kv, conv):
        ssm_B = ssm_layers * inner * state * SSM_BPW[ssm]
        kv_B = attn_layers * 2 * heads * hd * mod.CONTEXT * KV_BPW[kv]
        conv_B = ssm_layers * conv_channels * dconv * CONV_BPW[conv]
        return ssm_B, kv_B, conv_B

    # ---- reproduce the recorded floors exactly (their accounting, unmodified),
    #      then price bit widths they never scored (W5 is the unmeasured point).
    recorded = {s['bits']: s for s in json.loads(RECORDED.read_text())['scenarios']}
    reproduced = {}
    for bits in sorted(set(recorded) | {5}):
        rec = recorded.get(bits)
        entries = [mod.matrix_record(n, hdr['tensors'][n]['shape'], bits) for n in names]
        scales_B = sum(x['scale_F16_B'] for x in entries)
        ssm_B, kv_B, conv_B = resident('fp32', 'fp16', 'fp32')
        fixed = guards + ssm_B + conv_B + kv_B + controls_B + scales_B
        available = mod.RAM - fixed
        pin = mod.optimal_code_pin(entries, max(0, available))
        code_total = sum(x['code_B'] for x in entries)
        stream = code_total - pin['bytes_saved_on_PI']
        embed_row = math.ceil(h / mod.GROUP) * mod.GROUP * bits // 8
        pi = stream + kv_B + conv_B + embed_row
        secs = pi * mod.PI_TICKS_PER_B / mod.CP0_HZ
        if rec is not None:
            assert fixed == rec['fixed_RDRAM_B'], (bits, fixed, rec['fixed_RDRAM_B'])
            assert available == rec['code_pin_budget_B'], (bits, available)
            assert pin['bytes_saved_on_PI'] == rec['pinning']['bytes_saved_on_PI'], bits
            assert pin['selected'] == rec['pinning']['selected'], bits
            assert pi == rec['model_PI_B_per_token'], (bits, pi)
            assert abs(secs - rec['PI_only_lower_bound_seconds_per_token']) < 5e-7, bits
        else:
            # W5 has no recorded scenario; require group64 to stay byte-aligned
            assert mod.GROUP * bits % 8 == 0, bits
        reproduced[bits] = dict(code_total=code_total, scales_B=scales_B, pi=pi, secs=secs,
                                pin=pin, fixed=fixed, ssm_B=ssm_B, kv_B=kv_B, conv_B=conv_B,
                                entries=entries, guards=guards, controls_B=controls_B,
                                recorded=rec is not None)

    # ---- per-component byte ledger at W6 (what the token actually pays for)
    w6 = reproduced[6]
    groups = {
        'embedding+head (tied wte, full matrix / token)': lambda n: n == 'wte.weight',
        'mamba2 in_proj': lambda n: n.endswith('.mixer.in_proj.weight'),
        'mamba2 out_proj': lambda n: n.endswith('.mixer.out_proj.weight'),
        'mamba2 dt/xB/net controls (F32)': None,
        'attention wqkv': lambda n: n.endswith('.wqkv.weight'),
        'attention wo': lambda n: n.endswith('.wo.weight'),
        'mlp fc1': lambda n: n.endswith('.fc1.weight'),
        'mlp fc2': lambda n: n.endswith('.fc2.weight'),
    }
    ledger = []
    for label, pred in groups.items():
        if pred is None:
            continue
        b = sum(e['code_B'] for e in w6['entries'] if pred(e['name']))
        ledger.append((label, b))
    ledger.append(('per-row-group F16 scales', w6['scales_B']))
    ledger.append(('resident SSM state (F32, not PI-charged)', w6['ssm_B']))
    ledger.append(('resident KV128 (F16, PI-charged)', w6['kv_B']))
    ledger.append(('resident conv ring (F32, PI-charged)', w6['conv_B']))
    ledger.append(('runtime scratch + stage + libdragon + stack + safety priors', w6['guards']))
    ledger.append(('nonmat F32 controls', w6['controls_B']))

    # ---- frontier: resident dtypes x bit width
    rows = []
    base_w6 = reproduced[6]['secs']
    for ssm in SSM_BPW:
        for kv in KV_BPW:
            for conv in CONV_BPW:
                for bits in (4, 5, 6, 8):
                    entries = reproduced[bits]['entries']
                    scales_B = reproduced[bits]['scales_B']
                    ssm_B, kv_B, conv_B = resident(ssm, kv, conv)
                    fixed = guards + ssm_B + conv_B + kv_B + controls_B + scales_B
                    available = mod.RAM - fixed
                    if available < 0:
                        rows.append(dict(bits=bits, ssm=ssm, kv=kv, conv=conv,
                                         memory_satisfied=False, fixed_B=fixed))
                        continue
                    pin = mod.optimal_code_pin(entries, available)
                    code_total = sum(e['code_B'] for e in entries)
                    stream = code_total - pin['bytes_saved_on_PI']
                    embed_row = math.ceil(h / mod.GROUP) * mod.GROUP * bits // 8
                    pi = stream + kv_B + conv_B + embed_row
                    secs = pi * mod.PI_TICKS_PER_B / mod.CP0_HZ
                    rows.append(dict(bits=bits, ssm=ssm, kv=kv, conv=conv,
                                     fixed_B=fixed, pin_cap_B=available,
                                     pinned_B=pin['bytes_saved_on_PI'],
                                     pinned_count=len(pin['selected']),
                                     pi_B=pi, seconds=secs,
                                     tps=mod.CP0_HZ / (pi * mod.PI_TICKS_PER_B),
                                     delta_vs_W6_fp32=pct(secs, base_w6),
                                     memory_satisfied=True))

    # ---- structural bounds. Only codes are cart-streamed; scales sit in the
    #      resident fixed term and are not PI-charged per token.
    sec_per_byte = mod.PI_TICKS_PER_B / mod.CP0_HZ
    marginal = []
    # codes-only, zero-resident stream: what the decoder must fit inside
    bit_width_streams = []
    for bits in (4, 5, 6, 8):
        entries = reproduced[bits]['entries']
        code_total = sum(e['code_B'] for e in entries)
        stream_s = code_total * sec_per_byte
        bit_width_streams.append(dict(
            bits=bits,
            recorded=reproduced[bits]['recorded'],
            group_bytes=mod.GROUP * bits // 8,
            code_total_B=code_total,
            full_matrix_codes_only_seconds=stream_s,
            full_matrix_codes_only_tps=1.0 / stream_s,
            bytes_available_at_1_tps_0pct=1.0 / sec_per_byte,
            bytes_available_at_1_tps_10pct=0.90 / sec_per_byte,
            bytes_available_at_1_tps_20pct=0.80 / sec_per_byte,
            bytes_available_at_1_tps_30pct=0.70 / sec_per_byte,
            fits_1_tps_with_20pct_compute=code_total <= 0.80 / sec_per_byte,
        ))
    for bits in (4, 5, 6, 8):
        entries = reproduced[bits]['entries']
        code_total = sum(e['code_B'] for e in entries)
        marginal.append(dict(
            bits=bits,
            code_total_B=code_total,
            scale_resident_B=reproduced[bits]['scales_B'],
            all_pinned_floor_seconds=(reproduced[bits]['kv_B'] +
                                      reproduced[bits]['conv_B'] +
                                      math.ceil(h / mod.GROUP) * mod.GROUP * bits // 8) * sec_per_byte,
            seconds_saved_per_MB_resident=1e6 * sec_per_byte,
            seconds_saved_per_MiB_resident=1048576 * sec_per_byte,
            resident_needed_for_zero_stream_MB=code_total / 1e6,
        ))

    out = dict(
        schema='t64.pebble25.128.pi-frontier.v1',
        accounting_source=str(ROOFLINE),
        recorded_source=str(RECORDED),
        reproduced_recorded_floors_exactly=True,
        evidence_class='HOST-STATIC arithmetic over the Web lane roofline module; not a measurement',
        context_tokens=mod.CONTEXT,
        bandwidth_B_per_s=mod.CP0_HZ / mod.PI_TICKS_PER_B,
        base_w6_fp32_seconds=base_w6,
        reproduced={str(k): dict(code_total=v['code_total'], scales_B=v['scales_B'],
                                 fixed_B=v['fixed'], pin_cap_B=v['pin']['capacity_B'],
                                 pinned_B=v['pin']['bytes_saved_on_PI'],
                                 pinned=v['pin']['selected'], pi_B=v['pi'],
                                 seconds=v['secs']) for k, v in reproduced.items()},
        ledger_W6=[dict(component=k, bytes=v) for k, v in ledger],
        frontier=rows,
        structural_bounds=marginal,
        bit_width_streams=bit_width_streams,
    )
    (OUT / 'PEBBLE25_PI_FRONTIER.json').write_text(json.dumps(out, indent=2) + '\n')

    print(f'bandwidth {out["bandwidth_B_per_s"]:.0f} B/s  (reproduced floors exactly: yes)')
    print('\nledger W6 (bytes, % of code_total):')
    tot = w6['code_total']
    for k, v in ledger:
        print(f'  {k:60s} {v:>10,}  {100*v/tot:5.1f}% of codes')
    print('\nfrontier (seconds/token, delta vs W6 fp32/fp16/fp32):')
    for r in rows:
        if not r['memory_satisfied']:
            print(f"  W{r['bits']} ssm={r['ssm']} kv={r['kv']} conv={r['conv']}: RDRAM does not fit")
            continue
        print(f"  W{r['bits']} ssm={r['ssm']:4s} kv={r['kv']:4s} conv={r['conv']:4s} "
              f"pin_cap {r['pin_cap_B']:>8,} pinned {r['pinned_B']:>8,} "
              f"{r['seconds']:.6f}s {r['tps']:5.3f} tok/s {100*(r['seconds']/base_w6-1):+6.2f}%")
    print('\nstructural bounds:')
    for m in marginal:
        print(f"  W{m['bits']}: codes {m['code_total_B']:,} B, all-pinned floor "
              f"{m['all_pinned_floor_seconds']:.6f}s, resident needed to zero the "
              f"stream {m['resident_needed_for_zero_stream_MB']:.2f} MB")
    print('\ncodes-only, zero-resident stream (the wall any decoder must fit inside):')
    for b in bit_width_streams:
        print(f"  W{b['bits']}: {b['group_bytes']:>2d} B/group  {b['code_total_B']:>10,} B  "
              f"{b['full_matrix_codes_only_seconds']:.6f}s  {b['full_matrix_codes_only_tps']:5.3f} tok/s  "
              f"1 tok/s at 20% compute needs <= {b['bytes_available_at_1_tps_20pct']:,.0f} B  "
              f"{'FITS' if b['fits_1_tps_with_20pct_compute'] else 'OVER'}")
    print(f"\n1 MB (1e6 B) of resident freed = {marginal[0]['seconds_saved_per_MB_resident']*1e3:.2f} ms/token; "
          f"1 MiB = {marginal[0]['seconds_saved_per_MiB_resident']*1e3:.2f} ms/token")
    return out


def pct(v, base):
    return round(100 * (v / base - 1), 4)


if __name__ == '__main__':
    main()
