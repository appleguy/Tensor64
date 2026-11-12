#!/usr/bin/env python3
"""Source-bound *static* visitor placement, with a deliberately unplaced heap.

Run paired ledgers through HiGHS and the layout-v2 region geometry contract.
Only ELF-pinned prefix, stack reserve, and DFS-indexed SC64 tokenizer have
actual addresses. No optimizer may assert it placed the libdragon heap's
unknown allocations, and no speculative weight slot is a runtime allocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from check_ledger import BASE, SIZE, check_ledger
from optimize import COUNT_HZ, POLICY, SETUP_TICKS, BYTE_TICKS, solve

USB_START, USB_END = 0x3800000, 0x3900000
CART_TAIL, CART_SIZE = 0x3fe0000, 0x4000000
REGION_SCHEMA = Path(__file__).resolve().parents[1] / 'schemas/deployment_layout_v2.schema.json'
SAFE_ID = re.compile(r'^[a-z][a-z0-9_]{0,63}$')


def trace_decode(result: dict) -> dict:
    """Physical traced lookups: two short read DMAs per emitted piece, not bulk PI."""
    lines = result.get('lines', [])
    seen = []
    for line in lines:
        m = re.fullmatch(
            r'VISITOR,TOK_DECODE,id=(\d+),bytes=(\d+),pi_ticks=(\d+),'
            r'pi_reads=(\d+),pi_bytes=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+),hex=([0-9a-f]*)', line)
        if m:
            ids, length, ticks, calls, payload, wall, rate = map(int, m.groups()[:7])
            if rate != COUNT_HZ or calls <= 0 or payload < length or wall < ticks:
                raise ValueError('invalid tokenizer trace counter')
            seen.append((ids, length, ticks, calls, payload))
    if not result.get('passed') or len(seen) != result.get('tokens') or not seen:
        raise ValueError('no complete passing tokenizer decode trace')
    return dict(tokens=len(seen),
                pi_ticks=sum(r[2] for r in seen),
                pi_requests=sum(r[3] for r in seen),
                pi_bytes=sum(r[4] for r in seen),
                evidence_class='MEASURED-PHYS',
                valid_for='traced decoded token IDs/lengths; not other output distributions')


def _identity(ledger, build, run):
    if check_ledger(ledger)['verdict'] != 'PASS_LEDGER_V2_LIMITED':
        raise ValueError('visitor ledger fails v2 row contract')
    elf = build / 'build/obj/e2e_decoder_v1.elf'
    rom = build / 'build/e2e_decoder_v1.z64'
    identity = json.loads((build / 'build_identity.json').read_text())
    inputs = json.loads((run / 'inputs.json').read_text())
    result = json.loads((run / 'result.json').read_text())
    if (ledger['capture'] != str(run) or
        ledger['elf_sha256'] != hashlib.sha256(elf.read_bytes()).hexdigest() or
        ledger['rom_sha256'] != hashlib.sha256(rom.read_bytes()).hexdigest() or
        ledger['elf_sha256'] != identity['elf_sha256'] or
        ledger['rom_sha256'] != identity['rom_sha256'] or
        inputs.get('elf') != identity['elf_sha256'] or inputs.get('rom') != identity['rom_sha256'] or
        result.get('rom_sha256') != identity['rom_sha256'] or not result.get('passed') or
        result.get('rdram_highwater') != ledger['sampled_rdram_highwater_bytes']):
        raise ValueError('ELF/ROM/ledger/physical receipt identity mismatch')
    return result, identity


def _known_regions(ledger):
    rows = sorted(ledger['rows'], key=lambda r: r['start'])
    heap = next(r for r in rows if r['name'] == 'HEAP')
    stack = next(r for r in rows if r['name'] == 'stack reserve')
    if (rows[0]['start'] != BASE or heap['end'] != stack['start'] or
        stack['start'] != BASE + SIZE - 65536 or stack['end'] != BASE + SIZE or
        any(r['end'] > heap['start'] for r in rows if r['start'] < heap['start'])):
        raise ValueError('unexpected ELF/heap/stack physical geometry')
    return [
        ('linked_prefix', 'rdram', 0, heap['start'] - BASE, 1, 'linked ELF static image'),
        ('stack_reserve', 'rdram', stack['start'] - BASE, stack['size_bytes'], 16,
         'libdragon CPU/IRQ ABI reserve; painted watermark lower bound')
    ], heap


def _object(item, *, measured_counts=None):
    name, tier, offset, size, alignment, _ = item
    if not SAFE_ID.fullmatch(name) or offset % alignment:
        raise ValueError('invalid source-bound region ID/alignment')
    measured_counts = measured_counts or (0, 0)
    return dict(id=name, size_bytes=size, alignment_bytes=alignment,
                live_phases=['boot', 'decode'],
                bytes_per_token=measured_counts[0],
                requests_per_token=measured_counts[1],
                access_evidence='MEASURED' if measured_counts != (0, 0) else 'STATIC',
                fixed_tier=tier, fixed_offset=offset)


def _choose_tokenizer(legacy_peak, cart_peak, trace):
    """HiGHS minimization of PI lookup service under strict RDRAM policy.

    Two *measured complete visitor* memory states, not a synthetic sum of
    overlapping heap objects. Relinking/physical address choice follows in
    _solve_pinned and is checked against the respective ELF.
    """
    import highspy
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('random_seed', 0)
    use_cart = h.addBinary(name='tokenizer_cart')
    h.addConstr(legacy_peak + (cart_peak - legacy_peak) * use_cart <= POLICY)
    h.minimize(trace['pi_ticks'] * use_cart)
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise ValueError('HiGHS found no strict-policy tokenizer residency')
    cart = bool(round(h.val(use_cart)))
    return dict(choice='cart_sdram' if cart else 'rdram',
                objective='minimize measured-trace PI decode ticks with strict peak-memory policy',
                baseline_highwater_bytes=legacy_peak,
                cart_highwater_bytes=cart_peak,
                limit_bytes=POLICY,
                cart_pi_decode_ticks_per_trace=trace['pi_ticks'],
                evaluated_arm='complete paired physical visitor ROMs',
                selection='HiGHS deterministic binary MILP; not a relocation proof')


def _solve_pinned(regions, sample):
    objects = [_object(r, measured_counts=(sample['pi_bytes'], sample['pi_requests'])
                       if r[0] == 'tokenizer_cart' and sample else None) for r in regions]
    spec = dict(phases=['boot', 'decode'],
                capacities={'rdram': SIZE, 'cart_rom': CART_SIZE},
                rdram_policy_bytes=POLICY,
                excluded_ranges=[
                    dict(id='usb_log', tier='cart_rom',
                         offset_bytes=USB_START, size_bytes=USB_END-USB_START),
                    dict(id='cart_save_tail', tier='cart_rom',
                         offset_bytes=CART_TAIL, size_bytes=CART_SIZE-CART_TAIL)
                ], objects=objects)
    result = solve(spec)
    for target in regions:
        name, tier, off, size, align, _ = target
        p = next(r for r in result['placements'] if r['id'] == name)
        if (p['tier'], p['offset_bytes'], p['size_bytes']) != (tier, off, size):
            raise ValueError('HiGHS did not reproduce linked location: '+name)
    return result


def _v2_validate(regions):
    from jsonschema import Draft202012Validator
    schema = json.loads(REGION_SCHEMA.read_text())
    v = Draft202012Validator({'$defs': schema['$defs'], '$ref': '#/$defs/region'})
    seen = []
    for name, tier, off, size, align, source in regions:
        region = dict(id=name, tier=tier, offset_bytes=off, size_bytes=size,
                      reserved_bytes=size, alignment_bytes=align, role=source,
                      lifetime=dict(kind='static'), source_ref='linked_map')
        v.validate(region)
        if align <= 0 or align & (align-1) or off % align:
            raise ValueError('v2 physical alignment: '+name)
        limit = SIZE if tier == 'rdram' else CART_SIZE
        if off + size > limit:
            raise ValueError('v2 tier bound: '+name)
        if tier == 'cart_rom' and (off < USB_END and USB_START < off + size or
                                   off < CART_SIZE and CART_TAIL < off + size):
            raise ValueError('v2 excluded cart range: '+name)
        for a in seen:
            if a['tier'] == tier and off < a['offset_bytes'] + a['size_bytes'] and a['offset_bytes'] < off+size:
                raise ValueError('v2 live overlap: '+name)
        seen.append(region)
    return seen


def build_plan(legacy, cart, *, legacy_build, cart_build, legacy_run, cart_run,
               trace_result, trace_build):
    legacy_capture, legacy_id = _identity(legacy, legacy_build, legacy_run)
    cart_capture, cart_id = _identity(cart, cart_build, cart_run)
    if any(legacy.get(key) != cart.get(key) for key in
           ('tokenizer_sha256', 'id_map_sha256', 'base_rom_sha256')):
        raise ValueError('paired tokenizer/base identity differs')
    if legacy['tokenizer_location'] != 'rdram' or cart['tokenizer_location'] != 'cart_sdram':
        raise ValueError('expected old linked tables and new SC64 cart asset')
    tok_id = json.loads((trace_build / 'build_identity.json').read_text())
    if (tok_id.get('tokenizer_sha256') != legacy['tokenizer_sha256'] or
        tok_id.get('id_map_sha256') != legacy['id_map_sha256'] or
        trace_result.get('rom_sha256') != tok_id['rom_sha256']):
        raise ValueError('trace is not from the same tokenizer')
    trace = trace_decode(trace_result)
    residency = _choose_tokenizer(legacy_capture['rdram_highwater'],
                                  cart_capture['rdram_highwater'], trace)
    if residency['choice'] != 'cart_sdram':
        raise ValueError('current SC64 tokenizer solution conflicts with optimizer decision')
    before, before_heap = _known_regions(legacy)
    after, after_heap = _known_regions(cart)
    asset = cart['tokenizer_cart_asset']
    after += [('tokenizer_cart', 'cart_rom', asset['rom_offset'], asset['bytes'], 16,
               'DFS visitor_tok.bin; ROM payload in cart SDRAM')]
    _v2_validate(before)
    _v2_validate(after)
    legacy_solve = _solve_pinned(before, None)
    cart_solve = _solve_pinned(after, trace)
    freed = legacy_capture['rdram_highwater'] - cart_capture['rdram_highwater']
    prefix_freed = before[0][3] - after[0][3]
    if freed <= 0 or prefix_freed <= 0 or freed > prefix_freed + 4096:
        raise ValueError('paired physical high-water does not explain static shrink')
    # The output is for the *same* 64 traced pieces. Arithmetic replays a
    # sample; PI-v2 bulk law below is outside domain for <512 B random reads.
    sim_fit_pi = cart_solve['pi_ms_per_token'] / trace['tokens']
    sim_trace_pi = trace['pi_ticks'] * 1000 / COUNT_HZ / trace['tokens']
    chunks = [min(65536, freed-off) for off in range(0, freed, 65536)]
    bulk_ticks = sum(SETUP_TICKS + BYTE_TICKS * n for n in chunks)
    def meta(ledger, capture, pinned, heap, solved):
        return dict(rom_sha256=ledger['rom_sha256'], elf_sha256=ledger['elf_sha256'],
                    pinned_placements=solved['placements'], linker_prefix_end=heap['start'],
                    heap_envelope=dict(start=heap['start'], end=heap['end'],
                                       aggregate_used_bytes=heap['sampled_used_bytes'],
                                       free_bytes=heap['sampled_free_bytes'],
                                       address_ownership='libdragon allocator; NOT solver-placed'),
                    stack_reserve_bytes=65536,
                    stack_painted_proxy_bytes=ledger['stack_measurement']['observed_bytes']
                    if ledger.get('stack_measurement') else None,
                    highwater_measured_bytes=capture['rdram_highwater'],
                    highwater_margin_to_policy_bytes=POLICY - capture['rdram_highwater'],
                    physical_demo_inclusive_ms_per_token=(capture['wall_ticks'] * 1000 /
                                                          capture['ticks_per_sec'] / capture['tokens']))
    return dict(status='STATIC_PINNED_SOLVER_REPRODUCED_HEAP_UNPLACED',
                tokenizer_residency_decision=residency,
                evidence='MEASURED-PHYS receipts plus source-bound ELF/map; HiGHS and SIM estimates',
                baseline=meta(legacy, legacy_capture, before, before_heap, legacy_solve),
                solved=meta(cart, cart_capture, after, after_heap, cart_solve),
                measured_rdram_highwater_freed_bytes=freed,
                linked_prefix_freed_bytes=prefix_freed,
                cart_tokenizer_bytes=asset['bytes'],
                tokenizer_trace=trace,
                pi_cost=dict(
                    predicted_sim_trace_replay_ms_per_token=sim_trace_pi,
                    predicted_sim_out_of_domain_bulk_fit_ms_per_token=sim_fit_pi,
                    bulk_fit_undershoots_trace_factor=(sim_trace_pi / sim_fit_pi if sim_fit_pi else None),
                    physical_trace_source=str(trace_build),
                    pi_v2_calibration='docs/research_notes/2026-11-10_pi_timing_v2_physical_results.md',
                    pi_v2_validity='isolated 512..1048576 B; observed tokenizer reads 8..22 B, INVALID extrapolation',
                    description='Trace-shape replay of PI service, not a new hardware timing or full-token forecast',
                    hypothetical_freed_bytes_weight_streamed_each_token=dict(
                        freed_bytes=freed, bulk_chunks=chunks,
                        predicted_saved_ms_per_token_sim=bulk_ticks * 1000 / COUNT_HZ,
                        confidence='SIM what-if only; actual weight address, access count and allocator not verified')),
                v2_validation='region sub-schema and hard liveness/overlap/exclusion geometry only; full check_layout source_bound deliberately unavailable',
                limits=['Heap arena addresses, fragmentation, transfer slot retirement, and last-consumer phases not captured.',
                        'Legacy baseline physical high-water exceeds historical strict policy.',
                        'SC64 token-table fetches already implemented in prior visitor ROM; solver does not relink tokenizer symbols.',
                        'Proposed resident weights must not be linked at a speculative heap address.',
                        'Paired ROMs already validated on console; no new physical tests in this pass.'])


def emit(plan, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    (out / 'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    for name in ('baseline', 'solved'):
        part = plan[name]
        placements = part['pinned_placements']
        lines = [f'# {name}: source-bound static map, no heap suballocations placed']
        for p in placements:
            addr = (BASE if p['tier'] == 'rdram' else 0x10000000) + p['offset_bytes']
            lines.append(f"{p['id']:20s} tier={p['tier']:8s} addr=0x{addr:08x} size={p['size_bytes']}")
        heap = part['heap_envelope']
        lines.append(f"HEAP unplaced          tier=rdram    addr=0x{heap['start']:08x} "
                     f"capacity={heap['end']-heap['start']} sampled_used={heap['aggregate_used_bytes']}")
        (out / f'{name}_arena_map.txt').write_text('\n'.join(lines)+'\n')
    prefix = plan['solved']['linker_prefix_end']
    # Asserts only known static map; no fabricated dynamic placement. This
    # fragment is meant for the existing GNU ld script's INSERT extension.
    ld = f'''/* Generated, linked-ELF bound: no implicit heap relocation. */
SECTIONS {{
  .t64_layout_check 0 (INFO) : {{
    PROVIDE(__t64_expected_static_end = 0x{prefix:08x});
  }}
}} INSERT AFTER .bss;
ASSERT(__bss_end == 0x{prefix:08x}, "visitor static prefix moved; re-run ledger/solver");
'''
    (out / 'visitor_assert.ld').write_text(ld)
    (out / 'solved_assert.ld').write_text(ld)
    baseline_hex = f"0x{plan['baseline']['linker_prefix_end']:08x}"
    (out / 'baseline_assert.ld').write_text(ld.replace(f"0x{prefix:08x}", baseline_hex))
    cart = next(x for x in plan['solved']['pinned_placements'] if x['id']=='tokenizer_cart')
    header = f'''/* Generated source-bound constants; no allocator reservation implied. */
#ifndef T64_VISITOR_RDRAM_LAYOUT_V2_H
#define T64_VISITOR_RDRAM_LAYOUT_V2_H
#define T64_VISITOR_STATIC_END 0x{prefix:08x}u
#define T64_VISITOR_STACK_BASE 0x807f0000u
#define T64_VISITOR_TOKENIZER_ROM_OFFSET {cart['offset_bytes']}u
#define T64_VISITOR_TOKENIZER_BYTES {cart['size_bytes']}u
#endif
'''
    (out / 'visitor_layout.h').write_text(header)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-ledger', type=Path, required=True)
    p.add_argument('--cart-ledger', type=Path, required=True)
    p.add_argument('--legacy-build', type=Path, required=True)
    p.add_argument('--cart-build', type=Path, required=True)
    p.add_argument('--legacy-run', type=Path, required=True)
    p.add_argument('--cart-run', type=Path, required=True)
    p.add_argument('--trace-result', type=Path, required=True)
    p.add_argument('--trace-build', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    plan = build_plan(json.loads(args.legacy_ledger.read_text()),
                      json.loads(args.cart_ledger.read_text()),
                      legacy_build=args.legacy_build, cart_build=args.cart_build,
                      legacy_run=args.legacy_run, cart_run=args.cart_run,
                      trace_result=json.loads(args.trace_result.read_text()),
                      trace_build=args.trace_build)
    emit(plan, args.out)
    print(json.dumps({k:plan[k] for k in ('status','measured_rdram_highwater_freed_bytes',
                                          'linked_prefix_freed_bytes','pi_cost')},indent=2))


if __name__ == '__main__':
    main()
