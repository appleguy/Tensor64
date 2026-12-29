"""Audit the split-reader TBDL captures against the independent packed manifest.

Per-issuer bytes are inferred from the linked code paths and counters. No
per-address trace exists for these ROMs. Keep this adapter specific to their
counter semantics. New readers must report their own issuance evidence.
"""
import argparse
import json
from pathlib import Path

from codesign.tick_e2e.coverage import traffic_partition
from placement_coverage import phase_totals


# Paired controls use the same branch structure. An unknown link could issue
# gate/down via jg_run, making the head-only inference invalid.
LINKS = {
    'c598703068d35f576aa5cf26b04558050365a692648f6ed74b99f83a4f4c8a0a': 0x700,
    'e9f8d023f29b59862c75da2ccc7db562deeb13fa4f320a5b30ab8e8531d7cffa': 0x280,
}


def phase_rows(doc, p, waves):
    i = p['i']
    rows = []

    def add(rail, name, issuer, chooser, calls, size):
        if calls or size:
            rows.append(dict(id=(i, name), rail=rail, issuer=issuer,
                             chooser=chooser, calls=calls, bytes=size))

    if i:
        roles = phase_totals(doc, p, waves)[0]['by_role']
        paths = [('resident', 'joint', 'head', ('head',)),
                 ('resident_attention', 'atpi', 'attention', tuple(doc['attention'][0])),
                 ('resident_expert', 'xpi', 'expert', ('fill', 'hit'))]
        for resource, counter, label, names in paths:
            resident, observed = p[resource], p[counter]
            fill, hit = resident['fills'], resident['hits']
            cold, warm = resident['fill_bytes'], resident['hit_bytes']
            expected = [sum(roles.get(k, {}).get(field, 0) for k in names)
                        for field in ('calls', 'bytes')]
            if ([fill+hit, cold+warm] != expected or
                    (i == 1 and hit) or (i > 1 and fill) or
                    any(observed[k] != hit for k in ('pi', 'join', 'use', 'release')) or
                    (counter != 'joint' and observed['bytes'] != warm)):
                raise ValueError(f'phase {i}: {label} path cannot be isolated')
            # A prefill cache admission does not establish a generated SD issue.
            for rail in ('sd', 'pi'):
                add(rail, label+' fill', 'singleton', 'on_demand', fill, cold)
            if counter == 'joint':
                if observed['sd']:
                    raise ValueError('joint SD is outside the control profile')
                add('pi', label, 'jg_run', 'head_schedule', hit, warm)
            else:
                add('pi', label, counter, label+'_schedule', hit, warm)
        ring = p['ring']
        if (ring['posted'] != ring['pi'] or ring['ready'] != ring['pi'] or
                ring['pi'] != p['resident_expert']['bypass'] or
                ring['bytes'] != p['resident_expert']['bypass_bytes']):
            raise ValueError('rolling traffic differs from expert misses')
        for rail in ('sd', 'pi'):
            add(rail, 'expert bypass', 'ring', 'ring_schedule', ring['pi'], ring['bytes'])

    for role, values in p['operators'].items():
        if role not in ('head', 'attention', 'gate', 'down') and values['chunks']:
            for rail in ('sd', 'pi'):
                add(rail, role, 'singleton', 'native_reader', values['chunks'],
                    values['sectors'] * doc['sector_bytes'])
    for key in ('calls', 'bytes'):
        total = sum(r[key] for r in rows if r['issuer'] == 'singleton' and r['rail'] == 'sd')
        if total != p['singleton'][key]:
            raise ValueError(f'phase {i}: singleton {key} mismatch')
    return rows


def report(doc, capture):
    result = capture['result']
    rom = result['rom_zhash']
    if (rom not in LINKS or result['offset'] != LINKS[rom] or
            not result['physical'] or capture['idle'] != 'SAVE_DMA_COMPLETE,DONE' or
            result['packed']['lba'] != doc['image_lba']):
        raise ValueError('expected an idle-verified, matching domain comparison capture')
    phases = result['phases']
    if ([p['i'] for p in phases] != list(range(result['ids']['steps']+2)) or
            not result['ids']['stop'] or not result['terminal'].endswith('bad=0,drain=1,release=1')):
        raise ValueError('incomplete domain comparison')
    rows = [phase_rows(doc, p, result['waves']) for p in phases]

    def group(start, stop=None):
        totals = dict(
            sd=dict(calls=sum(p['sd_calls'] for p in phases[start:stop]),
                    bytes=sum(p['sd_bytes'] for p in phases[start:stop])),
            pi=dict(calls=sum(p['calls'] for p in phases[start:stop]),
                    bytes=sum(p['pi_bytes'] for p in phases[start:stop])))
        return traffic_partition([r for part in rows[start:stop] for r in part], totals)

    detail = []
    for i, p in enumerate(phases):
        imem = p.get('imem')
        detail.append(dict(phase=i, transfers=rows[i], rails=group(i, i+1),
                           imem_loads=sum(x['load'] for x in imem) if imem is not None else None,
                           imem_bytes=None, sp_dma_bytes=None))
    return dict(rom=rom, evidence='physical counters plus linked-path inference',
                addresses_observed=False, phases=detail, decode=group(2), whole=group(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('description', type=Path)
    parser.add_argument('score', type=Path)
    args = parser.parse_args()
    doc = json.loads(args.description.read_text())
    paired = json.loads(args.score.read_text())
    comparison = {}
    for key in ('baseline', 'selected'):
        capture, = paired[key]['captures'].values()
        comparison[key] = report(doc, capture)
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
