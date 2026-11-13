#!/usr/bin/env python3
"""Conditional complete byte layout; never writes or calls it a candidate ROM.

The baseline's entire image is retained including unknown filesystem/code bytes.
Relocating those bytes does not relocate their internal pointers; runtime and
filesystem rebuilding, trained parameters and a lifetime proof are mandatory.
"""
import json
from inventory import BASE, LIMIT, validate, solve, InfeasiblePlacement
from projections import make
from spaces import check

RDRAM_STRICT = 7597480
RDRAM_HARD = 8388608


def sample_ram(baseline, vocab):
    ram = baseline['rdram']
    # Partition is the linked physical address space, not an invented residual.
    nonheap = sum(x['size_bytes'] for x in ram['partition'] if x['name'] != 'HEAP')
    heap = ram['sampled_heap_used_bytes']
    head = next(s['size'] for s in baseline['cart']['sections'] if s['id'] == 'z3_head.bin')
    a = 32768+256  # exported rank-128 A codes + scales (g3 EXPORT_ABI.md)
    if nonheap + heap != ram['sampled_highwater_bytes'] or head < a or heap < head:
        raise ValueError('physical sample decomposition mismatch')
    # Counterfactual: remove the baseline loaded whole head, retain A, add an
    # 8 KiB B streaming stage, grow two four-byte/V output vectors. No allocator,
    # padding, lifetime, stack, or new runtime/code assumption is certified.
    parts = [dict(id='linked_nonheap_and_reserved_stack', size_bytes=nonheap+8*(vocab-16384), provenance='ELF/map partition; logits and q6 growth'),
             dict(id='sampled_heap_except_loaded_head', size_bytes=heap-head, provenance='captured heap usage less baseline load_asset z3_head'),
             dict(id='resident_head_a', size_bytes=a, provenance='export ABI rank-128 A'),
             dict(id='streamed_head_stage', size_bytes=8192, provenance='hypothetical streaming buffer')]
    requested = sum(p['size_bytes'] for p in parts)
    layouts = {}
    for policy in (RDRAM_STRICT, RDRAM_HARD):
        objects = [dict(id=p['id'], size_bytes=p['size_bytes'], alignment_bytes=1,
                        live_phases=['decode'], bytes_per_token=0, requests_per_token=0,
                        fixed_tier='rdram', access_evidence='ESTIMATED') for p in parts]
        try:
            result = solve(dict(phases=['decode'], capacities=dict(rdram=policy,cart_rom=LIMIT),
                                rdram_policy_bytes=policy, objects=objects))
            layouts[str(policy)] = dict(status=result['status'], placements=result['placements'])
        except InfeasiblePlacement:
            layouts[str(policy)] = dict(status='INFEASIBLE', placements=[])
    return dict(sampled_counterfactual_bytes=requested, strict_margin=RDRAM_STRICT-requested,
                hard_margin=RDRAM_HARD-requested, decomposition=parts, layouts=layouts,
                proof='OPEN: sampled heap aggregate, changed layout/runtime lifetimes, heap overhead and stack maximum unknown; solver placements are not actual addresses')


def validate_candidate(layout, expected, enforce_flat=True):
    sections = layout['sections']
    actual = {s['id'] for s in sections if not s['id'].startswith('alignment_before_')}
    if actual != set(expected) or len(actual) != len(expected):
        raise ValueError('omitted or unexpected mandatory section')
    size = layout['size_bytes']
    validate(sections, [s['id'] for s in sections], size,
             limit=LIMIT if enforce_flat else max(size,LIMIT))
    for s in sections:
        if 'cart_address' in s and int(s['cart_address'],16) != 0x10000000+s['offset']:
            raise ValueError('cart address mismatch')


def cart_layout(baseline, projection):
    sections, required = [], []
    cursor = 0
    def put(identifier, size, alignment, provenance, sha256=None):
        nonlocal cursor
        if size <= 0 or alignment <= 0 or alignment & (alignment-1): raise ValueError('bad section')
        pad = (-cursor) % alignment
        if pad:
            sections.append(dict(id='alignment_before_'+identifier, offset=cursor, size=pad,
                                 alignment=1, provenance='explicit projected alignment'))
            cursor += pad
        s = dict(id=identifier, offset=cursor, size=size, alignment=alignment, provenance=provenance,
                 cart_address=hex(0x10000000+cursor))
        if sha256: s['sha256'] = sha256
        sections.append(s); required.append(identifier); cursor += size
    v = projection['vocab']
    for s in baseline['cart']['sections']:
        if s['id'] == 'g3_rows.bin':
            put(s['id'], v*272, s['alignment'], 'shape-only; trained rows MISSING')
        elif s['id'] == 'z3_head.bin':
            put(s['id'], 33024+v*129//2, s['alignment'], 'shape-only; trained head MISSING')
        else:
            put(s['id'], s['size'], s['alignment'], 'baseline ROM bytes retained as hypothetical unchanged content; filesystem pointers require rebuild', s['sha256'])
    for i, s in enumerate(projection['sections']):
        put('tokenizer_'+s['id'], s['bytes'], 512 if i == 0 else 1,
            'diagnostic visitor tokenizer generated from '+projection['tokenizer_sha256'], s['sha256'])
    # Verify no omission even if a gap is replaced by a synthetic pad.
    expected = {s['id'] for s in baseline['cart']['sections']} | {'tokenizer_'+s['id'] for s in projection['sections']}
    if set(required) != expected: raise ValueError('incomplete required inventory')
    result = dict(size_bytes=cursor, capacity_bytes=LIMIT, overflow_bytes=max(0,cursor-LIMIT),
                  status='OVERFLOW' if cursor > LIMIT else 'CONDITIONAL_FIT',
                  sections=sections, required_sections=required,
                  warning='Illustrative complete reservation only: bytes are not a candidate ROM; file pointers/runtime/metadata need rebuild and size may change.')
    validate_candidate(result, expected, enforce_flat=False)
    if cursor <= LIMIT: validate_candidate(result, expected, enforce_flat=True)
    return result


def make_report():
    baseline = check(BASE/'build-phys/g5l2', BASE/'resab-B1')
    projections = make()
    variants = []
    for p in projections['variants']:
        variants.append(dict(name=p['name'], vocab=p['vocab'], cart=cart_layout(baseline,p),
                             rdram=sample_ram(baseline,p['vocab']), sd=baseline['sd'],
                             measured_tokenizer_sha256=p['tokenizer_sha256'], latency=p['latency']))
    return dict(schema='t64-whole-fit-counterfactual-v1', baseline='physical_16k_spaces.json', variants=variants,
                missing=['trained larger-vocab checkpoint/weights and export',
                         'candidate runtime, tokenizer integration, relocation and filesystem build',
                         'complete RDRAM allocation lifetimes, allocator/fragmentation and stack maximum',
                         'candidate checkpoint quality and physical streaming performance'],
                sd_note='Same separately addressed SD bank is retained as an assumption, not included in cart bytes.')

if __name__ == '__main__': print(json.dumps(make_report(), indent=2))
