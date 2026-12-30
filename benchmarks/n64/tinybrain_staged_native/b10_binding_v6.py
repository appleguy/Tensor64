"""Bind the first warm b10 wave for the v6 search from archived telemetry.

Run with an output directory. Pass binding.json to planner_build alongside
development/v6/b10-workload.json. Historical service costs rank proposals.
The guest still routes from live activations and generates its own decisions.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from planner_build import workload_info

NATIVE = Path(__file__).resolve().parent
DEV = NATIVE / 'development/v6'


def read(path):
    return json.loads(path.read_text())


def bind(output):
    def emit(name, value):
        path = output.resolve() / (name + '.json')
        path.write_text(json.dumps(value, separators=(',', ':')) + '\n')
        return str(path)

    base = read(NATIVE / 'v6_decision_inputs.json')
    timed = (DEV / read(DEV / 'tinybrain-search.json')['timed']).resolve()
    doc = read(DEV / 'description_v8.json')
    source = DEV / 'b10-workload.json'
    workload = read(source)
    info = workload_info(source)
    ranks = timed.parents[6] / 'training-lead/attention-20261228/v8-packed-projection-20261228/tbma-b42-b10-routes.json'
    archive = read(ranks)
    b = archive['cases'][workload['name']]
    if archive['packed_zhash'] != doc['image'] or b['input_ids'] != workload['prompt']:
        raise ValueError('b10 route archive and selected image or prompt disagree')
    fixed = timed / 'fixed-slots/JOINT-B10-FILL-SCORE.json'
    sequential = timed / 'staged-resident-b10/b10-frequency/SIM-SCORE.json'
    def phase(run):
        capture, = run['captures'].values()
        result = capture['result']
        if not result['physical'] or result['ids']['prefill'] != b['output_ids'][0]:
            raise ValueError('expected the physical b10 prefill trajectory')
        return result['phases'][2]
    measured = phase(read(fixed)['fixed'])
    head = phase(read(sequential))
    if any([p['input'], p['output']] != b['output_ids'][:2] for p in (measured, head)):
        raise ValueError('first warm trajectory differs across b10 sources')
    positions = [dict(phase=i, layer=r['layer'], position=r['position'], ids=r['experts'])
                 for i in (1, 2) for r in b['phases'][i]['routes']]
    demand = []
    exp = measured['resident_expert']
    for i, geometry in enumerate(doc['expert_layers']):
        rows = [r for r in positions if r['layer'] == i]
        expected = list(range(info['position'])) if i < doc['layers'] - 1 else [info['position'] - 1]
        if sorted(r['position'] for r in rows if r['phase'] == 1) != expected:
            raise ValueError(f'bad b10 prefill positions in layer {i}')
        counts = Counter(e for r in rows if r['phase'] == 1 for e in r['ids'])
        pin = exp['pin'][i]
        chosen = sorted(counts, key=lambda e: (-counts[e], e))[:pin.bit_count()]
        if sum(1 << e for e in chosen) != pin:
            raise ValueError(f'b10 prefill pins differ in layer {i}')
        route, = (r for r in rows if r['phase'] == 2)
        if (route['position'] != info['position'] or len(set(route['ids'])) != len(route['ids'])
                or sum(1 << e for e in route['ids']) != exp['used'][i]):
            raise ValueError(f'b10 warm route differs in layer {i}')
        for expert in sorted(route['ids']):
            for packet in geometry['packets']:
                role, row = packet['role'], packet['row']
                matrix = geometry['roles'][role]
                size = matrix['padded_bytes']
                index = expert * matrix['bands'] + packet['index']
                lba = matrix['first_lba'] + index * (size // doc['sector_bytes'])
                demand.append(dict(id=f'v8.l{i}.e{expert}.{role}.r{row}', role=role,
                                   offset=(lba-doc['image_lba'])*doc['sector_bytes'], lba=lba,
                                   padded=size, valid=matrix['valid_bytes'], resident=expert in chosen))
    for resident, field in ((True, 'hit_bytes'), (False, 'bypass_bytes')):
        if sum(r['padded'] for r in demand if r['resident'] == resident) != exp[field]:
            raise ValueError(f'expert demand differs from measured {field}')
    op = measured['operators']
    operators = {k: dict(count=dict(outside=v['wall']-v['reader'], sd=v['sd'], pi=v['pi']),
                         reads=v['reads'], pi_bytes=v['sectors']*doc['sector_bytes'])
                 for k, v in op.items()}
    packet = dict(phase=2, expert_demand_unordered=demand, operators=operators,
                  rail_count=measured['rail'], pi_calls=measured['calls'])

    # The embedding is the only token-indexed native fetch. Derive its exact
    # first sector and sector rounding before pricing the b10 native calls.
    old = read(timed / base['native'])['phases']['2']
    embed, *static = old['jobs']
    size = embed['valid_bytes']
    if embed['role'] != 'embed' or any(j['role'] == 'embed' for j in static):
        raise ValueError('expected one native embedding fetch at the start')
    offset = embed['file_offset'] + (measured['input'] - old['input'])*size
    sector, skip = divmod(offset, 512)
    sectors = (skip + size + 511)//512
    first = dict(embed, file_offset=offset, file_sector=sector, skip=skip, sectors=sectors,
                 lba=embed['lba'] - embed['file_sector'] + sector, pi_bytes=sectors*512)
    if sum(r['pi_bytes'] for r in [first, *static]) + measured['direct_bytes'] != measured['pi_bytes']:
        raise ValueError('native and packed bytes do not account for b10 PI traffic')
    native = dict(input=measured['input'], jobs=[first, *static],
                  operator_envelopes={k: op[k] for k in old['operator_envelopes']})
    # Service calibration is distinct from demand. Sequential resident head
    # provides a transfer estimate, not the exposed wait of overlapping DMA.
    def capture(row):
        return dict(captures=dict(b10=dict(result=dict(phases=[None, None, row]))))
    service = dict(i=2, resident=head['resident'], operators=dict(head=head['operators']['head']),
                   rail=head['rail'], resident_expert=exp)
    price, = read(timed/base['ring'])['baseline']['captures'].values()
    prior = price['result']['phases'][1]['ring']
    ring = dict(baseline=dict(captures=dict(calibration=dict(result=dict(phases=[None,dict(ring=prior)])))),
                rolling=capture({k: measured[k] for k in ('input','pi_bytes','direct_bytes')}))
    base.pop('incumbent', None)
    output.mkdir(parents=True, exist_ok=True)
    base.update(workload_info=info,
                routes=emit('routes',dict(positions=positions, source=str(ranks))),
                physical=emit('expert-demand',dict(phases=[None,None,packet], source=str(fixed))),
                native=emit('native',dict(phases={'2': native}, source=str(fixed))),
                service=emit('head',dict(**capture(service),source=str(sequential))),
                ring=emit('ring',ring),
                scope='b10 first warm. Host ranks, physical masks. Shared attention and LIST service proxies.')
    return emit('binding', base)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(bind(parser.parse_args().output))

# tensor64-console · GPT-6 · 01a2befd-fafc-78b0-838a-f6a960f02b7d · trial-r79.1
