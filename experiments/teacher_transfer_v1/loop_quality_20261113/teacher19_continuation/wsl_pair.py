#!/usr/bin/env python3
"""WSL Linux owner for the retained teacher19 pair: binds pair_runner.run_pair to real guards.

Run on W680 WSL as: setsid timeout -k 60 SECONDS python wsl_pair.py ATTEMPT GO.json SECONDS
GO.json is written by the Mac driver only after it read a current lease and byte-verified the
canonical inputs: {"lease_expires_epoch", "canonical_verified": true, "plan": sha, "gpu": uuid}.
Terminal events go to stdout as JSON lines; the Mac driver relays them. No GPU work starts unless
every guard passes. Outputs stay in WSL scratch until the Mac driver pulls and byte-compares them.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import job_reservation  # noqa: E402
import pair_runner  # noqa: E402
from destination_commands import GPU  # noqa: E402
from transfer_plan import FINALS, STARTS, MANIFEST_SHA  # noqa: E402

BASE = Path('/home/eval/t19')
CACHE = BASE / 'cache'
ATTEMPTS = BASE / 'attempts'
MIRROR = BASE / 'mirror'
PYTHON = '/home/eval/.venvs/t19/bin/python'
CLEANUP_ALLOWANCE = 900  # seconds kept before lease expiry for mirror/release after the last stage
MIN_FREE = 40960000000


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def smi(*args):
    return subprocess.run(['nvidia-smi', *args], check=True, capture_output=True, text=True, timeout=30).stdout


class Adapter:
    def __init__(self, go, owner_file, seconds):
        self.go = go
        self.owner_file = owner_file
        self.seconds = seconds
        self.wall_end = go['lease_expires_epoch'] - CLEANUP_ALLOWANCE

    def admission(self, deadline):
        if time.time() >= self.wall_end:
            raise TimeoutError('lease window (minus cleanup allowance) ended')
        if not self.go.get('canonical_verified') or self.go.get('gpu') != GPU:
            raise ValueError('go record not for this GPU or canonical copy unverified')

    def original_receipts(self, deadline):
        # Original strict receipt verifier ran against WRX sources on the Mac driver; here bind the copy.
        for arm in FINALS:
            start = CACHE / 'original/t' / ('out-' + arm + '19') / 'execution_start.json'
            if sha256(start) != STARTS[arm]:
                raise ValueError('original start receipt mismatch ' + arm)
        if sha256(CACHE / 'original/t/seeds/quality-queue-19-v2/teacher19_v2.manifest') != MANIFEST_SHA:
            raise ValueError('manifest mismatch')

    def runtime(self, deadline):
        r = subprocess.run([PYTHON, '-P', '-s', str(HERE / 'runtime_probe.py')], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise RuntimeError('runtime baseline mismatch: ' + r.stdout[-400:])

    def canonical_inputs(self, deadline):
        if self.go.get('plan') != MANIFEST_SHA:
            raise ValueError('go record plan mismatch')

    def cache_inputs(self, deadline):
        plan = json.loads((CACHE / 'meta/plan.json').read_text())['entries']
        for e in plan:
            if time.monotonic() >= deadline:
                raise TimeoutError('cache verify deadline')
            p = CACHE / e['destination']
            if p.is_symlink() or sha256(p) != e['sha256']:
                raise ValueError('cache byte mismatch ' + e['destination'])
        st = os.statvfs(BASE)
        if st.f_bavail * st.f_frsize < MIN_FREE:
            raise OSError('scratch free space below guard')

    def vacancy(self, deadline):
        uuids = smi('--query-gpu=uuid', '--format=csv,noheader').split()
        if GPU not in uuids:
            raise ValueError('GPU UUID absent')
        apps = smi('--query-compute-apps=gpu_uuid', '--format=csv,noheader').split()
        if GPU in apps:
            raise ValueError('GPU occupied')
        idx = uuids.index(GPU)
        used = int(smi('-i', str(idx), '--query-gpu=memory.used', '--format=csv,noheader,nounits').strip())
        if used > 1024:
            raise ValueError('GPU memory in use: %d MiB' % used)

    vacancy_for_owner = lambda self, owner, deadline: self.vacancy_owned(owner)  # noqa: E731

    def vacancy_owned(self, owner):
        # Between stages only our own (already exited) children may have used the GPU.
        self.vacancy(0)

    def plans(self, attempt):
        return pair_runner.component_plans(CACHE, ATTEMPTS, PYTHON, attempt)

    def reserve(self, attempt, deadline):
        (ATTEMPTS / attempt).mkdir(mode=0o700)
        rec = job_reservation.reserve(str(BASE / 'reservation'), attempt, self.owner_file, self.seconds)
        (ATTEMPTS / attempt / 'logs').mkdir()
        (ATTEMPTS / attempt / 'outbox').mkdir()
        (MIRROR / attempt).mkdir(parents=True)
        rec['attempt_dir'] = str(ATTEMPTS / attempt)
        return rec

    def outbox_root(self, owner):
        return owner['attempt_dir'] + '/outbox'

    def cancelled(self, owner):
        return os.path.exists(owner['attempt_dir'] + '/CANCEL')

    def start_arm(self, owner, arm):
        (ATTEMPTS / owner['attempt'] / arm).mkdir(mode=0o700)
        stat = open('/proc/self/stat').read().rsplit(')', 1)[1].split()
        rec = {'arm': arm, 'pid': os.getpid(), 'pgid': os.getpgrp(), 'starttime_ticks': stat[19],
               'owner_sha256': owner['owner_sha256'], 'deadline_epoch': owner['deadline_epoch']}
        (Path(owner['attempt_dir']) / (arm + '.owner.json')).write_text(json.dumps(rec, sort_keys=True) + '\n')

    def checkpoint(self, arm, deadline):
        if sha256(CACHE / 'original/t' / ('out-' + arm + '19') / 'final.pt') != FINALS[arm]:
            raise ValueError('checkpoint changed ' + arm)

    @contextlib.contextmanager
    def log(self, owner, arm, stage):
        with open(owner['attempt_dir'] + '/logs/%s-%s.log' % (arm, stage), 'wb') as f:
            yield f

    def check_outputs(self, owner, arm, plan):
        return pair_runner.component_output_check(CACHE, arm, plan)

    def mirror_and_verify(self, owner, arm, result, deadline):
        report = pair_runner.component_mirror(plan_output(owner, arm), MIRROR / owner['attempt'], arm, deadline)
        (Path(owner['attempt_dir']) / (arm + '.mirror.json')).write_text(json.dumps(report, sort_keys=True) + '\n')
        (Path(owner['attempt_dir']) / (arm + '.check.json')).write_text(json.dumps(result, sort_keys=True, default=str) + '\n')

    def release(self, owner, deadline):
        job_reservation.retire(str(BASE / 'reservation'), owner)

    def send_notice(self, event, deadline):
        print(json.dumps({'notice': event}, sort_keys=True), flush=True)


def plan_output(owner, arm):
    return str(ATTEMPTS / owner['attempt'] / arm)


def main():
    if len(sys.argv) != 4:
        sys.exit('usage: wsl_pair.py ATTEMPT GO.json SECONDS')
    attempt, go_path, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
    go = json.loads(Path(go_path).read_text())
    owner_file = str(HERE / 'wsl_pair.py')
    adapter = Adapter(go, owner_file, seconds)
    try:
        result = pair_runner.run_pair(adapter, attempt, time.monotonic() + seconds)
    except BaseException as e:
        print(json.dumps({'pair_error': type(e).__name__ + ': ' + str(e)[:300]}), flush=True)
        raise
    print(json.dumps({'pair_result': result}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
