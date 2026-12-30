"""Extract the measured V6 reader inputs, without recorded route ordering.

The output is a calibration for the original linked V6 geometry, not a
prediction of expert demand.  It is deliberately regenerated from the named
physical reports; never substitute a later decision's routes for live inputs.
"""
import argparse
import json
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


def capture(doc):
    key, value = next(iter(doc['captures'].items()))
    if len(doc['captures']) != 1:
        raise ValueError('expected one matched capture')
    return key, value['result']


def wrap(key, result):
    return {'captures': {key: {'result': result}}}


def extract(timed, lane, score):
    """Return relative output files using the existing reader's JSON ABI."""
    files = {}
    binding = json.loads(Path(__file__).with_name('v6_decision_inputs.json').read_text())
    binding.pop('routes', None)
    files['binding.json'] = binding
    name = 'fixed-slots/JOINT-RING-NATIVE-CHUNKS.json'
    native = read(timed, name)
    files['timed/' + name] = {'phases': {'2': native['phases']['2']}}
    name = 'planned-resident/SIM-PHYSICAL-DEMAND.json'
    physical = read(timed, name)
    # Only the one unordered measured calibration sample is used. Neither
    # ranks nor later decisions are inputs to the resulting reader.
    files['timed/' + name] = {'phases': [{}, {}, physical['phases'][2]]}
    for name in ('fixed-slots/DOWN-ACTIVE-SCORE.json',):
        key, result = capture(read(timed, name))
        files['timed/' + name] = wrap(key, {'phases': result['phases'][:3]})
    for name, arms in (('fixed-slots/JOINT-ATTENTION-SCORE.json', ('serial',)),
                       ('fixed-slots/JOINT-RING-SCORE.json', ('baseline', 'rolling'))):
        source = read(timed, name)
        files['timed/' + name] = {}
        for arm in arms:
            key, result = capture(source[arm])
            files['timed/' + name][arm] = wrap(key, {'phases': result['phases'][:3]})
    name = 'fixed-slots/JOINT-STRIP-SCORE.json'
    source = read(timed, name)
    files['timed/' + name] = {}
    for arm in ('baseline', 'strip'):
        key, result = capture(source[arm])
        phases = [result['phases'][0]] + [
            {k: phase[k] for k in ('i', 'sd_bytes', 'pi_bytes', 'sd_calls', 'qstrip')}
            for phase in result['phases'][1:]]
        files['timed/' + name][arm] = wrap(key, {
            'physical': result['physical'], 'hz': result['hz'],
            'ids': {k: result['ids'][k] for k in ('prefill', 'steps', 'stop', 't1', 't2', 't3')},
            'media': {'build': result['media']['build']}, 'phases': phases})
    name = 'fixed-slots/JOINT-TRACE-SCORE.json'
    traced = read(timed, name)['traced']
    key, result = capture(traced)
    phase = result['phases'][3]
    trace = [r for r in phase['trace'] if r['layer'] == 0 and r['role'] in (0, 1, 2, 3)]
    files['timed/' + name] = {'traced': {'captures': {key: {
        'rom': traced['captures'][key]['rom'],
        'result': {'phases': [{}, {}, {}, {'trace': trace}]}}}}}
    name = 'fixed-slots/SCALE-INTERVALS.json'
    files['timed/' + name] = {'packets': read(timed, name)['packets']}
    for name in ('sync/score.json', 'sync-value/score.json'):
        key, result = capture(read(timed, name))
        runs = [{'compact': False, 'bands': [{k: b[k] for k in ('i', 'enter', 'leave')}
                                              for b in r['bands']]}
                for r in result['runs'] if not r['compact']]
        files['timed/' + name] = wrap(key, {'runs': runs})
    for name in ('placement.json', 'precision_config.json', 'shape_v6_binding.json',
                 'shape_v6_grant.json'):
        files['lane/' + name] = read(lane, name)
    key, result = capture(json.loads(score.read_text())['baseline'])
    files['score.json'] = {'baseline': wrap(key, {'phases': result['phases'][:3]})}
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('timed', 'lane', 'score', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for name, value in extract(args.timed, args.lane, args.score).items():
        dest = args.out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()

# Author · console integration review · Codex GPT-6 · session ID unavailable
