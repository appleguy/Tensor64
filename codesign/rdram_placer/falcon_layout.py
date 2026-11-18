#!/usr/bin/env python3
"""Deterministic Falcon-H1-Tiny-90M memory layout across RDRAM, SC64 SDRAM, SD.

Inputs: the HF safetensors geometry (header only, no tensor data), a format plan
JSON (per tensor class: bits/group size/scale bytes, plus W4->W8 upgrade policy)
and the RDRAM fixed costs from falcon_fixed_costs.py.  Outputs: a per-tensor
manifest with tier and byte offset, the tokenizer tables in SC64 SDRAM, an RDRAM
ledger checked by check_ledger.py, and per-tier totals with headroom.

COMPUTED LAYOUT ONLY: every address is a plan, not a physical measurement, and
no runtime relocation is implied.  Tiers that overflow fail closed.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import falcon_fixed_costs  # noqa: E402
from check_ledger import check_ledger  # noqa: E402
from optimize import InfeasiblePlacement  # noqa: E402

RDRAM_BASE, RDRAM_BYTES = 0x80000000, 8 * 1024 * 1024
SC64_ALIGN, SD_ALIGN = 8, 512
STATE_ALIGN = 64


class LayoutInput(ValueError):
    """The supplied snapshot/config/plan is inconsistent."""


def _align(value, alignment):
    return (value + alignment - 1) & -alignment


def read_config(snapshot):
    snapshot = Path(snapshot)
    if snapshot.is_dir():
        found = (sorted(snapshot.glob('snapshots/*/config.json'))
                 or sorted(snapshot.glob('config.json')))
        if len(found) != 1:
            raise LayoutInput('missing model config under ' + str(snapshot))
        path = found[0]
    else:
        path = snapshot.parent / 'config.json'
    if not path.exists():
        raise LayoutInput('missing model config: ' + str(path))
    return json.loads(path.read_text())


def read_geometry(snapshot):
    """Params, shapes and classes from the safetensors header (data untouched)."""
    snapshot = Path(snapshot)
    if snapshot.is_dir():
        files = (sorted(snapshot.glob('snapshots/*/model.safetensors'))
                 or sorted(snapshot.glob('model.safetensors')))
    else:
        files = [snapshot]
    if len(files) != 1:
        raise LayoutInput('need exactly one model.safetensors: ' + str(snapshot))
    with files[0].open('rb') as f:
        length = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(length))
    tensors, end = [], 0
    for name in sorted(header):
        if name == '__metadata__':
            continue
        entry = header[name]
        shape = [int(x) for x in entry['shape']]
        elements = 1
        for n in shape:
            elements *= n
        begin, stop = (int(x) for x in entry['data_offsets'])
        if stop <= begin:
            raise LayoutInput(name + ': invalid data_offsets')
        end = max(end, stop)
        kind = ('embed' if name == 'model.embed_tokens.weight'
                else 'matrix' if len(shape) == 2 else 'vector')
        tensors.append({'name': name, 'dtype': entry['dtype'], 'shape': shape,
                        'elements': elements, 'class': kind})
    if not tensors or any(t['elements'] <= 0 for t in tensors):
        raise LayoutInput('empty or malformed safetensors geometry')
    return {'file': str(files[0]), 'tensors': tensors,
            'total_elements': sum(t['elements'] for t in tensors)}


def format_bytes(elements, fmt):
    bits = int(fmt['bits'])
    group = int(fmt.get('group_size') or 0)
    scale = int(fmt.get('scale_bytes') or 0)
    if bits <= 0 or group < 0 or scale < 0:
        raise LayoutInput('invalid format: ' + json.dumps(fmt))
    data = (elements * bits + 7) // 8
    scales = ((elements + group - 1) // group) * scale if group and scale else 0
    return data + scales


def tensor_formats(plan, tensors):
    classes, overrides = plan['classes'], plan.get('overrides', {})
    out = {}
    for t in tensors:
        fmt = overrides.get(t['name'], classes[t['class']])
        out[t['name']] = {'bits': fmt['bits'], 'group_size': fmt.get('group_size', 0),
                          'scale_bytes': fmt.get('scale_bytes', 0),
                          'bytes': format_bytes(t['elements'], fmt)}
    return out


def apply_upgrade(plan, tensors, formats, budget):
    """W4 -> W8 by largest tensor while the SC64 SDRAM budget holds."""
    upgrade = plan.get('upgrade')
    if not upgrade:
        return formats
    wanted = set(upgrade.get('classes', ['matrix', 'embed']))
    cand = sorted((t for t in tensors if t['class'] in wanted),
                  key=lambda t: (-t['elements'], t['name']))
    used = sum(f['bytes'] for f in formats.values())
    for t in cand:
        fmt = {'bits': upgrade['bits'], 'group_size': upgrade.get('group_size', 64),
               'scale_bytes': upgrade.get('scale_bytes', 0)}
        current = formats[t['name']]
        if all(fmt[k] == current[k] for k in ('bits', 'group_size', 'scale_bytes')):
            continue
        new = format_bytes(t['elements'], fmt)
        if used + new - current['bytes'] <= budget:
            formats[t['name']] = {**fmt, 'bytes': new}
            used += new - current['bytes']
        else:
            break  # largest-first prefix: stop where the budget is reached
    return formats


def place(tensors, formats, tokenizer_bytes, capacities, allow_sd=False):
    """Tokenizer first in SC64 SDRAM, then tensors by name; optional SD spill."""
    rows, used = [], {'sc64_sdram': 0, 'sd': 0}
    tokenizer = {'name': 'TOKENIZER_TABLES', 'tier': 'sc64_sdram', 'offset_bytes': 0,
                 'bytes': tokenizer_bytes}
    rows.append(tokenizer)
    used['sc64_sdram'] = _align(tokenizer_bytes, SC64_ALIGN)
    for t in sorted(tensors, key=lambda x: x['name']):
        size = formats[t['name']]['bytes']
        if used['sc64_sdram'] + size <= capacities['sc64_sdram']:
            tier = 'sc64_sdram'
            rows.append({'name': t['name'], 'tier': tier,
                         'offset_bytes': used[tier], 'bytes': size})
        elif allow_sd:
            tier = 'sd'
            rows.append({'name': t['name'], 'tier': tier,
                         'offset_bytes': _align(used[tier], SD_ALIGN), 'bytes': size})
        else:
            raise InfeasiblePlacement('%s: SC64 SDRAM overflow (%d + %d > %d)'
                                      % (t['name'], used['sc64_sdram'], size,
                                         capacities['sc64_sdram']))
        used[tier] = rows[-1]['offset_bytes'] + size
    return rows, used


def rdram_state_bytes(config, context):
    layers = int(config['num_hidden_layers'])
    kv_heads = int(config['num_key_value_heads'])
    head_dim = int(config['head_dim'])
    d_ssm = int(config['mamba_d_ssm'])
    heads = int(config['mamba_n_heads'])
    d_head = int(config['mamba_d_head'])
    d_state = int(config['mamba_d_state'])
    d_conv = int(config['mamba_d_conv'])
    groups = int(config.get('mamba_n_groups', 1))
    conv_width = d_ssm + 2 * groups * d_state  # conv1d channel count, e.g. 896
    return {
        'kv_bytes': layers * 2 * kv_heads * head_dim * 2 * context,
        'kv_bytes_per_token': layers * 2 * kv_heads * head_dim * 2,
        'ssm_fp32_bytes': layers * heads * d_head * d_state * 4,
        'ssm_fp16_bytes': layers * heads * d_head * d_state * 2,
        'conv_bytes': layers * conv_width * (d_conv - 1) * 4,
    }


def build_ledger(costs, runtime, state, staging_bytes):
    """Partition RDRAM exactly; HEAP absorbs the remaining computed slack."""
    rows = [('CODE', costs['components']['code']),
            ('RODATA', costs['components']['rodata']),
            ('DATA', costs['components']['data']),
            ('BSS', costs['components']['bss']),
            ('KV_CACHE', state['kv_bytes']),
            ('SSM_STATE', state['ssm_bytes']),
            ('CONV_STATE', state['conv_bytes']),
            ('ACTIVATIONS', runtime['activations_bytes']),
            ('WEIGHT_STAGING', staging_bytes),
            ('RSP_BUFFERS', costs['rsp_buffers_bytes']),
            ('FRAMEBUFFER', costs['framebuffer_bytes']),
            ('STACK_RESERVE', costs['stack_bytes'])]
    ledger = {'ledger_version': 'falcon-v1',
              'label': 'computed RDRAM reservation ledger (not physical)',
              'total_bytes': RDRAM_BYTES, 'unaccounted_bytes': 0, 'rows': []}
    cursor = RDRAM_BASE
    for name, size in rows:
        if not size:
            continue
        size = _align(size, STATE_ALIGN) if name in (
            'KV_CACHE', 'SSM_STATE', 'CONV_STATE', 'ACTIVATIONS', 'WEIGHT_STAGING') else size
        ledger['rows'].append({'name': name, 'start': cursor, 'end': cursor + size,
                               'size_bytes': size})
        cursor += size
    heap = RDRAM_BASE + RDRAM_BYTES - cursor
    if heap <= 0:
        raise InfeasiblePlacement('computed RDRAM ledger overflows: %d bytes over'
                                  % (cursor - RDRAM_BASE - RDRAM_BYTES))
    ledger['rows'].append({'name': 'HEAP', 'start': cursor, 'end': cursor + heap,
                           'size_bytes': heap, 'sampled_used_bytes': 0,
                           'sampled_free_bytes': heap})
    ledger['sampled_heap_used_bytes'] = 0
    ledger['sampled_heap_free_bytes'] = heap
    return ledger, cursor - RDRAM_BASE


def tokenizer_asset(path):
    path = Path(path)
    if path.is_dir():
        found = (sorted(path.glob('snapshots/*/tokenizer.json'))
                 or sorted(path.glob('tokenizer.json')))
        if len(found) != 1:
            raise LayoutInput('cannot resolve tokenizer.json under ' + str(path))
        path = found[0]
    data = path.read_bytes()
    import hashlib
    return {'path': str(path), 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}


def plan_layout(plan, geometry, config, costs, capacities, runtime, tokenizer):
    formats = tensor_formats(plan, geometry['tensors'])
    sdram_budget = capacities['sc64_sdram'] - _align(tokenizer['bytes'], SC64_ALIGN)
    formats = apply_upgrade(plan, geometry['tensors'], formats, sdram_budget)
    rows, used = place(geometry['tensors'], formats, tokenizer['bytes'], capacities,
                       allow_sd=plan.get('overflow') == 'sd')
    if capacities.get('sd') is not None and used['sd'] > capacities['sd']:
        raise InfeasiblePlacement('%s: SD overflow %d > %d' % (plan['id'], used['sd'],
                                                              capacities['sd']))
    if used['sc64_sdram'] > capacities['sc64_sdram']:
        raise InfeasiblePlacement('%s: SC64 SDRAM overflow' % plan['id'])
    state = rdram_state_bytes(config, runtime['context_length'])
    staging = (runtime['staging_slots'] * runtime['staging_slot_bytes']
               if used['sd'] else 0)
    ssm_fp32 = state['ssm_fp32_bytes']
    base = (falcon_fixed_costs.total_bytes(costs) + state['kv_bytes']
            + state['conv_bytes'] + runtime['activations_bytes'] + staging)
    fits_fp32 = base + ssm_fp32 <= RDRAM_BYTES
    state['ssm_bytes'] = ssm_fp32 if fits_fp32 else state['ssm_fp16_bytes']
    if base + state['ssm_bytes'] > RDRAM_BYTES:
        raise InfeasiblePlacement('%s: RDRAM overflow even with FP16 SSM state' % plan['id'])
    ledger, rdram_used = build_ledger(costs, runtime, state, staging)
    verdict = check_ledger(ledger)
    if verdict['verdict'] == 'FAIL':
        raise InfeasiblePlacement('%s: RDRAM ledger invalid: %s'
                                  % (plan['id'], verdict['errors']))
    placed = {r['name']: r for r in rows}
    tensors = [{'name': t['name'], 'class': t['class'], 'elements': t['elements'],
                'dtype': t['dtype'], 'shape': t['shape'],
                'format': {k: formats[t['name']][k] for k in ('bits', 'group_size', 'scale_bytes')},
                'bytes': formats[t['name']]['bytes'],
                'tier': placed[t['name']]['tier'],
                'offset_bytes': placed[t['name']]['offset_bytes']}
               for t in geometry['tensors']]
    by_tier = {}
    for t in tensors:
        by_tier.setdefault(t['tier'], {'bytes': 0, 'tensors': 0})
        by_tier[t['tier']]['bytes'] += t['bytes']
        by_tier[t['tier']]['tensors'] += 1
    totals = {
        'rdram': {'used_bytes': rdram_used, 'capacity_bytes': RDRAM_BYTES,
                  'headroom_bytes': RDRAM_BYTES - rdram_used, 'tensors': 0},
        'sc64_sdram': {'used_bytes': used['sc64_sdram'],
                       'capacity_bytes': capacities['sc64_sdram'],
                       'headroom_bytes': capacities['sc64_sdram'] - used['sc64_sdram'],
                       'tensors': by_tier.get('sc64_sdram', {}).get('tensors', 0),
                       'tokenizer_bytes': tokenizer['bytes']},
        'sd': {'used_bytes': used['sd'],
               'capacity_bytes': capacities.get('sd'),
               'headroom_bytes': (None if capacities.get('sd') is None
                                  else capacities['sd'] - used['sd']),
               'tensors': by_tier.get('sd', {}).get('tensors', 0)}}
    return {'id': plan['id'], 'tensors': tensors, 'tier_totals': totals,
            'tokenizer': {**tokenizer, 'tier': 'sc64_sdram', 'offset_bytes': 0},
            'rdram_ledger': ledger, 'check_ledger': verdict['verdict'],
            'ssm_state': 'fp32' if fits_fp32 else 'fp16',
            'ssm_fp32_fits': fits_fp32,
            'ssm_fp32_headroom_bytes': RDRAM_BYTES - (base + ssm_fp32),
            'weight_bytes': sum(t['bytes'] for t in tensors),
            'upgraded_tensors': sum(
                1 for t in tensors
                if (t['format']['bits'], t['format']['group_size'], t['format']['scale_bytes'])
                != (plan['classes'][t['class']]['bits'],
                    plan['classes'][t['class']].get('group_size', 0),
                    plan['classes'][t['class']].get('scale_bytes', 0)))}


def render_md(manifest):
    lines = ['# Falcon-H1-Tiny-90M computed memory layout (not physical)', '',
             'Snapshot: `%s`' % manifest['snapshot'], '',
             'Params: %d (embedding/LM head tied, counted once). Context: %d tokens.'
             % (manifest['geometry']['total_elements'], manifest['context_length']), '',
             'Fixed RDRAM costs: %s' % manifest['fixed_costs']['provenance'], '',
             '| plan | tier | tensors | used B | capacity B | headroom B |',
             '| --- | --- | --- | --- | --- | --- |']
    for p in manifest['plans']:
        for tier in ('rdram', 'sc64_sdram', 'sd'):
            t = p['tier_totals'][tier]
            cap = '-' if t['capacity_bytes'] is None else str(t['capacity_bytes'])
            head = '-' if t['headroom_bytes'] is None else str(t['headroom_bytes'])
            lines.append('| %s | %s | %d | %d | %s | %s |'
                         % (p['id'], tier, t['tensors'], t['used_bytes'], cap, head))
        lines += ['', '%s: weights %d B, tokenizer %d B at SC64 SDRAM offset 0, '
                  'SSM state %s (FP32 headroom %d B), ledger %s.'
                  % (p['id'], p['weight_bytes'], p['tokenizer']['bytes'], p['ssm_state'],
                     p['ssm_fp32_headroom_bytes'], p['check_ledger']), '']
        lines.append('| row | start | end | bytes |')
        lines.append('| --- | --- | --- | --- |')
        for row in p['rdram_ledger']['rows']:
            lines.append('| %s | 0x%08x | 0x%08x | %d |'
                         % (row['name'], row['start'], row['end'], row['size_bytes']))
        lines.append('')
    lines.append('Every number is a computed layout reservation, not a physical measurement.')
    return '\n'.join(lines) + '\n'


def load_inputs(plan_path, fixed_path):
    plan = json.loads(Path(plan_path).read_text())
    if plan.get('schema_version') != 'falcon-format-plan-v1':
        raise LayoutInput('unsupported format plan schema')
    costs = falcon_fixed_costs.load(fixed_path)
    runtime = plan['runtime']
    capacities = {'rdram': plan['tiers']['rdram_bytes'],
                  'sc64_sdram': plan['tiers']['sc64_sdram_bytes'],
                  'sd': plan['tiers'].get('sd_capacity_bytes')}
    if capacities['rdram'] != RDRAM_BYTES:
        raise LayoutInput('RDRAM capacity must be 8 MiB for the falcon ledger')
    tokenizer = tokenizer_asset(plan['tokenizer']['path'])
    return plan, costs, runtime, capacities, tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True,
                   help='HF snapshot dir or model.safetensors')
    p.add_argument('--plan-file', type=Path, default=HERE / 'falcon_format_plan.json')
    p.add_argument('--fixed-costs', type=Path,
                   help='ELF or fixed-cost JSON; default: in-tree ELF then snapshot')
    p.add_argument('--out', type=Path, required=True, help='new output directory')
    args = p.parse_args()
    plan, costs, runtime, capacities, tokenizer = load_inputs(args.plan_file, args.fixed_costs)
    config = read_config(args.snapshot)
    geometry = read_geometry(args.snapshot)
    if runtime['context_length'] > int(config['max_position_embeddings']):
        raise LayoutInput('context exceeds max_position_embeddings')
    plans = [plan_layout(spec, geometry, config, costs, capacities, runtime, tokenizer)
             for spec in plan['plans']]
    manifest = {'schema': 't64-falcon-layout-manifest-v1',
                'label': 'computed layout, not physical',
                'snapshot': geometry['file'], 'context_length': runtime['context_length'],
                'geometry': {'total_elements': geometry['total_elements'],
                             'embed_elements': next(t['elements'] for t in geometry['tensors']
                                                    if t['name'] == 'model.embed_tokens.weight')},
                'fixed_costs': {k: costs[k] for k in
                                ('provenance', 'components', 'stack_bytes',
                                 'framebuffer_bytes', 'rsp_buffers_bytes')},
                'tokenizer': {**tokenizer, 'tier': 'sc64_sdram', 'offset_bytes': 0},
                'plans': plans}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'layout_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.out / 'rdram_ledger.json').write_text(
        json.dumps({p['id']: p['rdram_ledger'] for p in plans}, indent=2) + '\n')
    (args.out / 'layout.md').write_text(render_md(manifest))
    for p_ in plans:
        print(p_['id'], 'weights', p_['weight_bytes'], 'ssm', p_['ssm_state'],
              'rdram headroom', p_['tier_totals']['rdram']['headroom_bytes'],
              'sc64', p_['tier_totals']['sc64_sdram']['used_bytes'],
              'sd', p_['tier_totals']['sd']['used_bytes'])


if __name__ == '__main__':
    main()
