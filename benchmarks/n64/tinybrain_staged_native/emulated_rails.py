"""Bind the V6 plan to observed routes and replay the emulator's actual SD and PI issues."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re

from codesign.tick_e2e.rail_replay import Transfer, pi_windows, replay
from description_v8 import matrix_band
from plan_observation import validate
from planner_build import DEFAULT, options


def native_requests(group, ids, sector, extents):
    if group['relocation'] == 'fixed':
        for r in group['requests']:
            yield r, r['lba'], r['pi_bytes']
        return
    if group['relocation'] == 'window':
        ids = range(group['rows'])
    elif group['relocation'] != 'embed':
        raise ValueError('unrecognized native relocation')
    template, = group['requests']
    width = group['call_bytes']
    for i in ids:
        if not 0 <= i < group['rows']:
            raise ValueError('native row out of range')
        index, skip = divmod(group['file_offset'] + i * width, sector)
        count = (skip + width + sector - 1) // sector
        for first, lba, length in extents:
            if first <= index and index + count <= first + length:
                yield template, lba + index - first, count * sector
                break
        else:
            raise ValueError('native transfer crosses an unbound file extent')


def expected(read, result, prompt):
    whole = read('whole-schedule')
    cold = read('cold-schedule')
    desc = read('model-description')
    policy = read('placement')
    layout = policy['placement']
    extents = read('lifecycle')['files']['native']['extents']
    sector = desc['sector_bytes']
    groups = {g['id']: g for g in whole['groups']}
    ids = result['ids']
    inputs = [[], prompt] + [[ids['prefill' if i == 0 else f't{i}']] for i in range(ids['steps'])]
    for phase, tokens in enumerate(inputs):
        for g in groups.values():
            if g['kind'] == 'native' and g['bootstrap'] == (phase == 0):
                for r, lba, size in native_requests(g, tokens, sector, extents):
                    yield Transfer(phase, lba, r['cart'], r['ram'] & 0x1fffffff, size, True)
        if not phase:
            continue
        prefill = phase == 1
        for g in (cold if prefill else policy)['groups']:
            if not prefill and g['kind'] != 'dense':
                continue
            for r in g['requests']:
                if r['cart'] is not None:
                    ram = cold['landing'][0] if prefill else r['ram']
                    yield Transfer(phase, r['lba'], r['cart'], ram & 0x1fffffff, r['pi_bytes'], prefill)

    # Resolve expert identities only from admitted fanouts and placed slots.
    for wave in result['waves']:
        phase, layer = wave['phase'], wave['layer']
        for expert in range(desc['experts']):
            bit = 1 << expert
            if not wave['used'] & bit:
                continue
            bypass = bool(wave['bypass'] & bit)
            fill = bool(wave['fill'] & bit)
            if not bypass:
                slot = layout['layers'][layer]['slots'][wave['next'].index(expert)]
                base = layout['slots'][slot]['payload'][0]
            for mode in (('bypass',) if bypass else ('gate', 'down')):
                for r in groups[f'experts.{layer}.{mode}']['requests']:
                    role = r['role']
                    matrix = desc['expert_layers'][layer]['roles'][role]
                    ordinal, rem = divmod(r['row'], matrix['rows'])
                    if rem or matrix['padded_bytes'] != r['pi_bytes']:
                        raise ValueError('invalid expert band template')
                    band = matrix_band(desc, matrix, layer, role, expert, ordinal, r['id'])
                    cart = r['cart'] if bypass else base + r['offset']
                    ram = cold['landing'][0] if fill else r['ram']
                    yield Transfer(phase, band.lba, cart, ram & 0x1fffffff, r['pi_bytes'], bypass or fill)


def observations(rows):
    for line in rows:
        key, *values = line.split()
        clock, src, dst, size = map(int, values)
        if key == 'L':
            yield 'sd', clock, src, dst + 0x10000000, size
        elif key == 'P':
            yield 'pi', clock, src, dst, size
        else:
            raise ValueError(f'unrecognized issue {key}')


def pi_events(rows):
    for line in rows:
        tag, *values = line.split()
        if tag == 'W':  # SP weight use is reported separately from PI.
            continue
        if tag not in ('F', 'J'):
            raise ValueError(f'unrecognized PI completion {tag}')
        tick, ram, size = map(int, values)
        yield ('finish' if tag == 'F' else 'idle'), tick, ram, size


def trajectory(log):
    return [line.split(',setup=')[0] for line in log.splitlines()
            if line.startswith(('TBDS,WAVE,', 'TBDS,PLACE,', 'TBDS,IDS,', 'TBDS,END,'))]


def check(trace, capture, bundle=DEFAULT):
    return check_capture(trace, json.loads((capture / 'capture.json').read_text()),
                         (capture / 'usb.log').read_text(), bundle)


def check_capture(trace, metadata, raw, bundle=DEFAULT):
    """The hardware fixture comes from the capture, separately from the plan."""
    options(bundle)
    doc = json.loads(bundle.read_text())
    rom = doc['reference_rom']
    if (trace / 'join.out').read_text().split()[0] != rom or metadata['rom_zhash'] != rom:
        raise ValueError('different ROMs')
    result = validate(raw, rom_zhash=rom, fixture=metadata.get('target'))
    if trajectory(raw) != trajectory((trace / 'join.log').read_text()):
        raise ValueError('trajectory or slot mismatch')
    def read(name):
        return json.loads((bundle.parent / doc['inputs'][name]).read_text())
    source = Path(__file__).with_name('native.c').read_text()
    prompt = [int(x) for x in re.search(r'static const int prompt\[\]=\{([^}]+)', source)[1].split(',')]
    bounds = json.loads((trace / 'windows.json').read_text())['bounds']
    with (trace / 'pl.txt').open() as f:
        rows = list(observations(f))
    demands = list(expected(read, result, prompt))
    sector = read('model-description')['sector_bytes']
    # The PI write may settle a queued SD command whose modeled start
    # precedes it. Compare callback order and timestamp order independently.
    inversions = []
    for a, b in zip(rows, rows[1:]):
        if b[1] < a[1]:
            if ((a[0], b[0]) != ('pi', 'sd') or
                    bisect_right(bounds, a[1]) != bisect_right(bounds, b[1]) or
                    (a[2] < b[3] + b[4] and b[3] < a[2] + a[4])):
                raise ValueError("unexpected clock reversal")
            inversions.append(a[1] - b[1])
    ordered = sorted(rows, key=lambda row: row[1])
    phases = replay(demands, ordered, bounds, sector)
    evidence = {}
    custody = trace / 'custody.txt'
    if custody.is_file():
        with custody.open() as stream:
            evidence['emulator_pi_windows'] = pi_windows(ordered, pi_events(stream), bounds)
    if inversions:
        if replay(demands, rows, bounds, sector, rail_clocks=True) != phases:
            raise ValueError("callback and timestamp order disagree")
    for i, (totals, physical) in enumerate(zip(phases, result['phases'], strict=True)):
        if totals != dict(sd_calls=physical['sd_calls'], pi_calls=physical['calls'],
                          sd_bytes=physical['sd_bytes'], pi_bytes=physical['pi_bytes']):
            raise ValueError(f'phase {i} differs from physical totals')
    return dict(rom=rom, phases=phases, totals={k: sum(p[k] for p in phases) for k in phases[0]},
                clock_reversals=len(inversions), max_reversal_ticks=max(inversions, default=0),
                address_evidence='emulator', physical_evidence='trajectory and phase totals',
                **evidence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--bundle', type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(check(args.trace, args.capture, args.bundle), indent=2))


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
