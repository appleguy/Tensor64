"""Link the deployed mixed v6 guest from a planner bundle, without operating a console."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'tinybrain'
REPO = HERE.parents[2]
DEFAULT = REPO.parent / 'lead' / 'tinybrain-development.json'


def produce(config, out, *, producer=None, bind=None):
    """Run the selected planners, then reconcile the actual generated inputs before link."""
    config, out = config.resolve(), out.resolve()
    spec = json.loads(config.read_text())
    if spec['schema'] != 'tinybrain-search-v1' or spec['adapter'] != 'mixed-v6':
        raise ValueError('unsupported planner description')
    if out.exists():
        raise ValueError('choose a fresh planner output directory')
    params = dict(spec['options'])
    def resolve(path):
        return (config.parent / path).resolve()
    paths = {key: resolve(spec[key]) for key in ('timed', 'lane', 'link', 'score')}
    for key in ('imem_plan', 'session_plan', 'model_description', 'producer_evidence'):
        if key in params:
            params[key] = resolve(params[key])
    if 'position' not in params:
        raise ValueError('the known prompt length is required')
    offsets = spec.get('offsets')
    if offsets is not None and (not offsets or any(type(x) is not int or x < 0 for x in offsets)):
        raise ValueError('invalid landing offsets')
    if producer is None:
        from planner_producer import produce as producer
    if bind is None:
        from token_inputs import TokenInputs
        bind = TokenInputs.deployed
    # No prompt answers or routes are passed to the offline selector.
    inputs = bind(paths['timed'], paths['lane'], routes=(), landing_count=2,
                  offsets=None if offsets is None else tuple(offsets))
    files, audit = producer(inputs=inputs, out=out, options=params, **paths)
    doc = dict(schema='tinybrain-development-v1', strict_tickets=True,
               inputs={key: os.path.relpath(p, out) for key, p in files.items()})
    bundle = out / 'bundle.json'
    bundle.write_text(json.dumps(doc, indent=2)+'\n')
    summary, _ = options(bundle)
    if (summary['candidate'] != audit['candidate'] or summary['slots'] != audit['slots']
            or summary['planned_early_sd'] != audit['early_sd']):
        raise ValueError('selected plan and reader inputs disagree')
    (out / 'search.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(dict(bundle=str(bundle), search=audit), sort_keys=True), flush=True)
    return bundle


def reconcile_split(split, cold, waves):
    from joint_split_schedule import validate_actions
    if (split['schema'] != 'tick-split-v1' or split['image'] != cold['image']
            or split['landing'] != cold['landing']):
        raise ValueError('split schedule differs from the cold link')
    streams = {(w['layer'], w['role']): len(w['packets']) for w in waves}
    pending = {}
    for g in cold['groups']:
        key = g['layer'], g['role']
        if key in streams:
            if streams.pop(key) != len(g['requests']) or g['id'] in pending:
                raise ValueError('mismatched dense stream')
            pending[g['id']] = len(g['requests'])
    if streams or len(pending) != len(waves):
        raise ValueError('missing or duplicated matrix')
    placed = dict.fromkeys(pending, 0)
    packets = early = 0
    for chunk in split['chunks']:
        key, first, count = chunk['id'], chunk['first'], chunk['count']
        if (type(first) is not int or placed.get(key) != first or type(count) is not int
                or not 0 < count < 256 or first + count > pending[key]):
            raise ValueError('split chunks must partition the corresponding cold packets')
        placed[key] += count
        rows = chunk['actions']
        if chunk['backend'] == 'split':
            validate_actions(count, rows)
            packets += count
            early += sum(row[1] == 'SD_ISSUE' and i > 0 and rows[i-1][1] == 'PI_JOIN_RESTORE'
                         for i, row in enumerate(rows))
        elif chunk['backend'] != 'compound' or rows != []:
            raise ValueError('unknown split backend or unexpected actions')
    if not pending or placed != pending:
        raise ValueError('incomplete dense cold schedule')
    return dict(split_packets=packets, planned_early_sd=early)


def reconcile(policy, whole, dense, mixed):
    """Cross-check the producer's selected stream and three reader inputs."""
    selection = policy['selection']
    index = selection['index']
    if type(index) is not int or not 0 <= index < len(selection['rows']):
        raise ValueError('no feasible policy was exported')
    winner = selection['rows'][index]
    if any(layout != winner['windows'] for layout in
           (whole['layout'], dense['layout'], mixed['layout'])):
        raise ValueError('linked landings differ from the selected windows')
    if (whole['image'] != mixed['image'] or
            whole['image'] != policy['placement']['packed_image']):
        raise ValueError('different packed images in one plan')
    if len(policy['placement']['slots']) != winner['slots']:
        raise ValueError('resident packing differs from selection')
    groups = policy['groups']
    expected = policy['bootstrap'] + [g for g in groups if g['kind'] != 'dense']
    if whole['groups'] != expected:
        raise ValueError('native or expert schedule differs from selected policy')
    matrices = [g for g in groups if g['kind'] == 'dense']
    for g, wave in zip(matrices, dense['waves'], strict=True):
        layer = -1 if g['role'] == 'head' else g['layer']
        if ((layer, g['role']) != (wave['layer'], wave['role']) or
                g['actions'] != wave['actions']):
            raise ValueError(f"{g['id']}: selected matrix or action order changed")
        for request, packet in zip(g['requests'], wave['packets'], strict=True):
            if ((request['lba'], request['cart'], request['pi_bytes'], request['valid_bytes'], request['row'])
                    != (packet['lba'], packet['source'], packet['bytes'], packet['valid'], packet['row'])):
                raise ValueError(f"{g['id']}: matrix transfer changed")
        for request, op, _, slot in g['actions']:
            if op == 'PI_ISSUE' and g['requests'][request]['ram'] != whole['layout'][slot][0]:
                raise ValueError(f"{g['id']}: selected destination changed")
    return dict(candidate=winner['label'], matrices=len(matrices), groups=len(expected),
                slots=winner['slots'], image=whole['image'], status=selection['status'])


def options(bundle):
    config = json.loads(bundle.read_text())
    if config['schema'] != 'tinybrain-development-v1':
        raise ValueError('unknown development plan')
    paths = {key: (bundle.parent / value).resolve() for key, value in config['inputs'].items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = reconcile(*(json.loads(paths[name].read_text()) for name in
                          ('placement', 'whole-schedule', 'token-waves', 'mixed-issue-plan')))
    sources = {
        'policy': HERE / 'multi_policy.inc', 'template': HERE / 'ahead_policy.inc',
        'down-policy': HERE / 'down_policy.inc', 'head-policy': HERE / 'head_pi_policy.inc',
        'transport': CORE / 'v8_image_c_ahead.h', 'controller': CORE / 'v8_image_c_head_pi.h',
        'abi': HERE / 'joint_guest.h', 'actions': HERE / 'joint_actions.inc',
        'placement-policy': HERE / 'placement_policy.inc',
        'attention-actions': HERE / 'attention_actions.inc', 'roll-controller': CORE / 'v8_image_c_roll.h',
    }
    required = {'placement', 'producer-evidence', 'model-description', 'whole-schedule', 'token-waves',
                'mixed-issue-plan', 'precision-plan', 'imem-plan', 'session-plan'}
    if 'cold-schedule' in paths:
        required.add('cold-schedule')
        cold = json.loads(paths['cold-schedule'].read_text())
        document = json.loads(paths['whole-schedule'].read_text())
        if (cold['image'] != summary['image'] or cold['landing'] != document['layout'][0]
                or cold['schema'] != 'tick-whole-v1'):
            raise ValueError('different cold image or linked landing')
        summary['cold_templates'] = sum(len(g['requests']) for g in cold['groups'])
    if 'split-schedule' in paths:
        if not config.get('strict_tickets') or 'cold-schedule' not in paths:
            raise ValueError('split schedules require strict tickets and cold inputs')
        required.add('split-schedule')
        waves = json.loads(paths['token-waves'].read_text())['waves']
        summary.update(reconcile_split(json.loads(paths['split-schedule'].read_text()), cold, waves))
    if set(paths) != required:
        raise ValueError(f'wrong development inputs: {sorted(set(paths) ^ required)}')
    flags = ['--checked-lookup', '--rolling-cache-strip', '--head-grants', '2', '--attention-arm', 'early']
    if type(config.get('strict_tickets', False)) is not bool:
        raise ValueError('strict_tickets must be a boolean')
    if config.get('strict_tickets'):
        if 'cold-schedule' not in paths:
            raise ValueError('strict tickets require a cold schedule')
        flags.append('--strict-tickets')
        summary['strict_tickets'] = True
    for name, path in {**sources, **paths}.items():
        flags.extend(['--'+name, str(path)])
    return summary, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--bundle', type=Path,
                        default=Path(os.environ.get('T64_PLAN') or DEFAULT))
    selection.add_argument('--produce', type=Path, help='solve from a linked model description')
    parser.add_argument('--plan-out', type=Path, help='fresh directory for solver output')
    parser.add_argument('--check', action='store_true', help='compare exported inputs without the SDK')
    parser.add_argument('--output', type=Path, help='new SDK build directory on mac.local')
    args = parser.parse_args()
    if bool(args.produce) != bool(args.plan_out):
        parser.error('use --produce and --plan-out together')
    sys.path[:0] = [str(HERE), str(CORE), str(REPO)]
    try:
        bundle = produce(args.produce, args.plan_out) if args.produce else args.bundle
        summary, flags = options(bundle)
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.error(f'{error}. Set T64_PLAN to the development bundle')
    print(json.dumps(summary, sort_keys=True), flush=True)
    if not args.check:
        from datetime import datetime
        output = args.output or (Path('/Volumes/NVM/T64-build') /
                                 datetime.now().strftime('tinybrain-planned-%Y%m%d-%H%M%S-%f'))
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(REPO), str(CORE), str(HERE),
                                             env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
        print(f'Linking on mac.local in {output}', flush=True)
        return subprocess.call([sys.executable, '-B', str(HERE / 'joint_guest_build.py'),
                                *flags, '--output', str(output)], cwd=REPO, env=env)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
