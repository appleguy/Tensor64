#!/usr/bin/env python3
"""Recover observation/copying of an existing WSL pair after Mac driver loss.

Never launches a model stage. The Linux helper only probes state and requests
cooperative cancellation 60s before the original owner deadline. All source,
snapshots, notifications and verified copied outputs remain on Mac NVM.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile
import time

BASE = Path('/home/eval/t19')
CANONICAL = Path('/Volumes/NVM/Tensor64-Private/working/teacher19-wsl-canonical')
PYTHON = '/home/eval/.venvs/t19/bin/python'
GPU = 'GPU-a2f24189-1da3-8b2b-db58-abba5a12904c'
ARMS = ('sqqwen', 'sqnemo')
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2',
       'w680', 'wsl.exe', '-d', 'Ubuntu-26.04', '--']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def proc_identity(pid):
    try:
        text = (Path('/proc') / str(pid) / 'stat').read_text()
    except FileNotFoundError:
        return None
    fields = text.rsplit(')', 1)[1].split()
    return {'pid': int(pid), 'starttime_ticks': fields[19], 'pgid': int(fields[2]),
            'state': fields[0]}


def matches(current, expected):
    return (current is not None and current.get('state') != 'Z'
            and all(str(current[k]) == str(expected[k]) for k in ('pid', 'starttime_ticks', 'pgid')))


def atomic_json(path, record):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(record, stream, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def probe(args):
    root = BASE / 'attempts' / args.attempt
    owners = {arm: json.loads((root / (arm + '.owner.json')).read_text())
              for arm in ARMS if (root / (arm + '.owner.json')).exists()}
    identity = proc_identity(args.pid)
    events = [json.loads(p.read_text()) for p in sorted((root / 'outbox').glob('*.json'))]
    reports = {arm: json.loads((root / (arm + '.mirror.json')).read_text())
               for arm in ARMS if (root / (arm + '.mirror.json')).exists()}
    logs = {p.name: p.stat().st_size for p in (root / 'logs').glob('*.log')}
    metadata = {str(p.relative_to(root)): sha(p)
                for p in list(root.glob('*.json')) + list((root / 'logs').glob('*.log'))
                + list((root / 'outbox').glob('*')) if p.is_file() and not p.is_symlink()}
    gpu = subprocess.run(['nvidia-smi', '-i', GPU, '--query-compute-apps=pid',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True,
                         check=True, timeout=20).stdout.strip()
    print(json.dumps({'owners': owners, 'process': identity, 'events': events,
                      'reports': reports, 'logs_bytes': logs, 'metadata_files': metadata, 'gpu_apps': gpu,
                      'guard_owner': json.loads((root / 'recovery-guard-owner.json').read_text())
                      if (root / 'recovery-guard-owner.json').exists() else None,
                      'cancel_requested': (root / 'CANCEL').exists()}), flush=True)


def guard(args):
    root = BASE / 'attempts' / args.attempt
    with (root / 'recovery-deadline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = {'pid': args.pid, 'pgid': args.pgid, 'starttime_ticks': args.start}
        atomic_json(root / 'recovery-guard-owner.json',
                    {'process': proc_identity(os.getpid()), 'source_sha256': sha(__file__),
                     'original_owner': expected, 'deadline': args.deadline, 'purpose': 'deadline cancellation request'})
        while matches(proc_identity(args.pid), expected):
            if time.time() >= args.deadline - 60:
                # Cancellation is observed by the existing run_owned loop, which
                # retires its child group. Do not kill the outer owner here.
                (root / 'CANCEL').touch(exist_ok=True)
                atomic_json(root / 'recovery-deadline.json',
                            {'requested_at': time.time(), 'owner': expected,
                             'original_deadline': args.deadline, 'quiescence_proven': False})
                return
            time.sleep(min(5, max(.1, args.deadline - 60 - time.time())))


def remote(*argv, data=None, timeout=45):
    result = subprocess.run(SSH + list(argv), input=data, capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError('WSL command failed: ' + result.stderr[-400:].decode(errors='replace'))
    return result.stdout


def validate_snapshot(snapshot, args):
    expected = {'pid': args.pid, 'pgid': args.pgid, 'starttime_ticks': args.start}
    if not snapshot['owners']:
        raise ValueError('original owner receipt absent')
    for receipt in snapshot['owners'].values():
        if any(str(receipt[k]) != str(expected[k]) for k in expected):
            raise ValueError('owner receipt changed')
        if receipt['owner_sha256'] != args.owner_sha or receipt['deadline_epoch'] != args.deadline:
            raise ValueError('owner source/deadline changed')
    for event in snapshot['events']:
        valid = ((event.get('arm') in ARMS and event.get('event') in ('END SUCCESS', 'ERROR'))
                 or (event.get('arm') == 'pair' and event.get('event') == 'RELEASE'))
        if event.get('attempt') != args.attempt or not valid:
            raise ValueError('invalid terminal outbox event')
    current = snapshot['process']
    if current is not None and not matches(current, expected) and current['state'] != 'Z':
        raise ValueError('owner PID reused or group changed')
    return matches(current, expected)


def verify_files(root, report):
    if not isinstance(report, dict) or not report:
        raise ValueError('empty mirror report')
    for name, digest in report.items():
        rel = PurePosixPath(name)
        if (not name or rel.is_absolute() or '..' in rel.parts
                or not re.fullmatch('[0-9a-f]{64}', str(digest))):
            raise ValueError('unsafe mirror entry')
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file() or sha(path) != digest:
            raise ValueError('mirror copy hash/path mismatch')
    return len(report)


def copy_arm(root, attempt, arm, report):
    report_pin = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    dest = root / (arm + '-' + report_pin[:16])
    if (dest / 'VERIFIED.json').exists():
        verify_files(dest / 'files', report)
        return str(dest)
    # Preserve any prior interrupted copy; retries create a new exclusive slot.
    if dest.exists():
        dest = Path(tempfile.mkdtemp(prefix=arm + '-retry-', dir=root))
    else:
        dest.mkdir(mode=0o700)
    files = dest / 'files'
    files.mkdir()
    with subprocess.Popen(SSH + ['timeout', '-k', '10', '600', 'tar', '-C',
                                 str(BASE / 'mirror' / attempt / arm), '-cf', '-', '.'],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
            archive.extractall(files, filter='data')
        if proc.wait(timeout=30):
            raise RuntimeError('mirror transfer failed')
    count = verify_files(files, report)
    atomic_json(dest / 'VERIFIED.json', {'files': count, 'sha256_by_path': report})
    return str(dest)


def copy_metadata(root, attempt, report):
    dest = Path(tempfile.mkdtemp(prefix='terminal-metadata-', dir=root))
    argv = SSH + ['timeout', '-k', '10', '120', 'tar', '-C', str(BASE / 'attempts' / attempt),
                  '--exclude=./sqqwen', '--exclude=./sqnemo', '-cf', '-', '.']
    with subprocess.Popen(argv, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
            archive.extractall(dest, filter='data')
        if proc.wait(timeout=30):
            raise RuntimeError('metadata transfer failed')
    verify_files(dest, report)
    return str(dest)


def notify(attempt, message):
    result = subprocess.run(
        ['/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail', 'send', '--role',
         'tensor64-lead', '--sender', 't64-teacher19-recovery'],
        input='teacher19 %s recovery: %s\n' % (attempt, message),
        text=True, capture_output=True, timeout=30)
    return result.returncode == 0


def observe(args):
    from registry_lease import check
    lease = Path(args.lease)
    acquired = json.loads(lease.read_text())
    now = datetime.now(timezone.utc)
    end = datetime.fromtimestamp(args.deadline + 900, timezone.utc)
    if acquired['host'] != 'w680' or acquired['gpu'] != GPU:
        raise ValueError('unexpected lease destination')
    check(lease.parent, acquired, now=now, deadline=end, holder='tensor64-lead')
    root = CANONICAL / 'recovery' / args.attempt
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / 'observer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_file = root / 'state.json'
        state = json.loads(state_file.read_text()) if state_file.exists() else {'sent': [], 'copies': {}}
        state.update(observer_pid=os.getpid(), observer_started=time.time(), deadline=args.deadline + 900)
        atomic_json(state_file, state)
        code = Path(__file__).read_bytes()
        helper = str(BASE / 'attempts' / args.attempt / ('recovery-' + hashlib.sha256(code).hexdigest()[:16] + '.py'))
        guard_cmd = ('nohup setsid %s -s %s guard %s --pid %d --pgid %d --start %s --deadline %.9f '
                     '> %s/recovery-guard.log 2>&1 < /dev/null & echo $!\n') % (
                         PYTHON, helper, args.attempt, args.pid, args.pgid, args.start, args.deadline,
                         BASE / 'attempts' / args.attempt)
        state['observer_source_sha256'] = hashlib.sha256(code).hexdigest()
        startup_failures = 0
        while time.time() < args.deadline - 60:
            try:
                remote('tee', helper, data=code)
                initial = json.loads(remote(PYTHON, '-s', helper, 'probe', args.attempt, '--pid', str(args.pid)))
                validate_snapshot(initial, args)
                state['guard_launch_reply'] = remote('bash', '-s', data=guard_cmd.encode()).decode().strip()
                state['helper_installed'] = True
                break
            except Exception as exc:
                startup_failures += 1
                state.update(helper_installed=False, startup_failures=startup_failures,
                             error=str(exc)[:600])
                atomic_json(state_file, state)
                if startup_failures == 3:
                    notify(args.attempt, 'recovery helper NOT installed; destination unavailable or identity check failed: ' + str(exc)[:250])
                time.sleep(min(30, max(.1, args.deadline - 60 - time.time())))
        else:
            state['terminal'] = 'RECOVERY_STARTUP_DEADLINE; remote state unverified'
            atomic_json(state_file, state)
            notify(args.attempt, state['terminal'])
            return
        atomic_json(state_file, state)
        failures = 0
        while time.time() < args.deadline + 900:
            try:
                snapshot = json.loads(remote(PYTHON, '-s', helper, 'probe', args.attempt, '--pid', str(args.pid)))
                alive = validate_snapshot(snapshot, args)
                state['last_observed'] = time.time()
                state['snapshot'] = snapshot
                failures = 0
                for arm, report in snapshot['reports'].items():
                    if arm not in ARMS:
                        raise ValueError('unexpected mirror arm')
                    if arm not in state['copies']:
                        state['copies'][arm] = copy_arm(root, args.attempt, arm, report)
                for event in snapshot['events']:
                    key = event['arm'] + ':' + event['event']
                    if key not in state['sent'] and notify(args.attempt, 'durable event=' + key):
                        state['sent'].append(key)
                atomic_json(state_file, state)
                if not alive and not snapshot['gpu_apps']:
                    if 'metadata_copy' not in state:
                        state['metadata_copy'] = copy_metadata(root, args.attempt, snapshot['metadata_files'])
                    outcome = ('OUTPUTS_COPIED' if set(state['copies']) == set(ARMS)
                               and {a + ':END SUCCESS' for a in ARMS} <= set(state['sent'])
                               else 'TERMINAL_INCOMPLETE')
                    if notify(args.attempt, outcome + '; Linux owner absent, 3090 compute-app list empty; review before lease handback'):
                        state['terminal'] = outcome
                        atomic_json(state_file, state)
                        return
            except Exception as exc:
                failures += 1
                state['error'] = str(exc)[:600]
                state['consecutive_failures'] = failures
                atomic_json(state_file, state)
                if failures == 3:
                    notify(args.attempt, 'observer error; model restart NOT attempted: ' + str(exc)[:250])
            time.sleep(min(30, max(.1, args.deadline + 900 - time.time())))
        state['terminal'] = 'OBSERVER_DEADLINE; quiescence/handback requires review'
        atomic_json(state_file, state)
        notify(args.attempt, state['terminal'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probe', 'guard', 'observe'))
    parser.add_argument('attempt')
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--pgid', type=int)
    parser.add_argument('--start')
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--owner-sha')
    parser.add_argument('--lease')
    args = parser.parse_args()
    if not re.fullmatch('[a-z0-9]{8,24}', args.attempt) or args.pid <= 1:
        parser.error('invalid attempt or owner PID')
    if args.mode != 'probe' and (not args.pgid or args.pgid <= 1 or not args.start
                                 or not args.start.isdigit() or not args.deadline
                                 or not time.time() < args.deadline < time.time() + 86400):
        parser.error('positive owner identity and finite future deadline required')
    if args.mode == 'observe' and (not args.lease or not args.owner_sha
                                  or not re.fullmatch('[0-9a-f]{64}', args.owner_sha)):
        parser.error('lease and original owner SHA required')
    {'probe': probe, 'guard': guard, 'observe': observe}[args.mode](args)


if __name__ == '__main__':
    main()
