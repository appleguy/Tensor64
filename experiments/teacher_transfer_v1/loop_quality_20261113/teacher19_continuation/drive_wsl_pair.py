#!/usr/bin/env python3
"""Mac finite driver for the W680 WSL teacher19 pair (stable owner; no daemon).

  drive_wsl_pair.py run ATTEMPT SECONDS LEASE_JSON [--src SHA8]
  drive_wsl_pair.py cancel ATTEMPT ARM          # exact PID+starttime match, owned group only

run: reads the *current* lease record (Mac-side, read only), re-verifies canonical bytes and the
original receipts on WRX, starts wsl_pair.py under setsid/timeout in WSL, relays arm END/ERROR/RELEASE
notices to tensor64-lead (retryable, failures recorded), then pulls attempt+mirror back to canonical
NVM and byte-compares every mirrored file. The lease token is never copied or printed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from destination_commands import GPU  # noqa: E402
from transfer_plan import MANIFEST_SHA  # noqa: E402

C = Path(os.path.realpath('/Volumes/NVM/Tensor64-Private/working/teacher19-wsl-canonical'))
DISTRO = 'Ubuntu-26.04'
BASE = '/home/eval/t19'
PY = '/home/eval/.venvs/t19/bin/python'
MAIL = '/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail'
CLEANUP = 900


def wsl(*argv, stdin=None, **kw):
    return subprocess.Popen(['ssh', '-o', 'BatchMode=yes', 'w680', 'wsl.exe', '-d', DISTRO, '--', *argv],
                            stdin=stdin, **kw)


def wsl_run(*argv, data=None, timeout=600):
    r = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'w680', 'wsl.exe', '-d', DISTRO, '--', *argv],
                       input=data, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError('wsl %s failed: %s' % (argv[0], r.stderr[-300:]))
    return r.stdout


def notify(attempt, text):
    body = 'teacher19 wsl continuation=%s %s\n' % (attempt, text)
    for i in range(3):
        r = subprocess.run([MAIL, 'send', '--role', 'tensor64-lead', '--sender', 't64-teacher19-wsl'],
                           input=body, text=True, capture_output=True, timeout=30)
        if r.returncode == 0:
            return True
        time.sleep(2)
    (C / 'attempts').mkdir(exist_ok=True)
    with open(C / 'attempts' / (attempt + '.UNDELIVERED'), 'a') as f:
        f.write(body)
    return False


def lease_window(path, seconds):
    """Compare the current locked registry record (read only) via registry_lease.check."""
    from datetime import timedelta
    from registry_lease import check, _instant
    p = Path(path)
    rec = json.loads(p.read_text())
    if rec.get('gpu') != GPU or rec.get('host') != 'w680' or p.name != 'w680--%s.json' % GPU:
        raise ValueError('lease is not the w680 3090 record')
    now = datetime.now(timezone.utc)
    check(p.parent, rec, now=now, deadline=now + timedelta(seconds=seconds + CLEANUP), holder='tensor64-lead')
    return _instant(rec['expires_at']).timestamp()


def pull(attempt):
    if b'YES' not in wsl_run('bash', '-s', data=('[ -d %s/attempts/%s ] && echo YES || echo NO' % (BASE, attempt)).encode(), timeout=60):
        return None  # guards failed before reservation: nothing to pull
    dest = C / 'attempts' / attempt
    dest.mkdir(parents=True)
    for part in ('attempts', 'mirror'):
        p = wsl('tar', '-C', BASE + '/' + part, '-cf', '-', attempt, stdout=subprocess.PIPE)
        with tarfile.open(fileobj=p.stdout, mode='r|') as t:
            (dest / part).mkdir()
            t.extractall(dest / part, filter='data')
        if p.wait():
            raise RuntimeError('pull failed: ' + part)
    return dest


def verify_pull(dest, attempt):
    n = 0
    for arm in ('sqqwen', 'sqnemo'):
        rep = dest / 'attempts' / attempt / (arm + '.mirror.json')
        if not rep.exists():
            continue
        for rel, sha in json.loads(rep.read_text()).items():
            f = dest / 'mirror' / attempt / arm / rel
            h = hashlib.sha256()
            with open(f, 'rb') as fh:
                for b in iter(lambda: fh.read(1 << 20), b''):
                    h.update(b)
            if h.hexdigest() != sha:
                raise ValueError('pulled byte mismatch ' + str(f))
            n += 1
    return n


def run(a):
    end = lease_window(a.lease, a.seconds)
    subprocess.run([sys.executable, '-s', str(HERE / 'verify_copy.py'), str(C / 'meta/teacher19_v2.manifest'), str(C)],
                   check=True, env=dict(os.environ, PYTHONPATH=str(HERE)), capture_output=True)
    pre = subprocess.run(['ssh', 'WRX80', 'python3 -s -'], input=(HERE / 'receipt_preflight.py').read_text(),
                         text=True, check=True, capture_output=True, timeout=1800).stdout
    json.loads(pre)
    go = json.dumps({'lease_expires_epoch': end, 'canonical_verified': True, 'gpu': GPU, 'plan': MANIFEST_SHA})
    wsl_run('tee', BASE + '/go-%s.json' % a.attempt, data=go.encode())
    src = BASE + '/src/' + a.src
    cmd = ['setsid', '-w', 'timeout', '-k', '60', str(int(a.seconds)), PY, '-P', '-s', src + '/wsl_pair.py',
           a.attempt, BASE + '/go-%s.json' % a.attempt, str(a.seconds)]
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    notify(a.attempt, 'STARTED %s deadline_s=%d lease_end_epoch=%d' % (started, a.seconds, end))
    p = wsl(*cmd, stdout=subprocess.PIPE, text=True)
    err = None
    for line in p.stdout:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if 'notice' in m:
            ev = m['notice']
            notify(a.attempt, 'arm=%s event=%s' % (ev['arm'], ev['event']))
        elif 'pair_error' in m:
            err = m['pair_error']
    rc = p.wait()
    status = 'pair rc=%s%s' % (rc, (' error=' + err) if err else '')
    try:
        dest = pull(a.attempt)
        status += ' pulled_files_verified=%d' % verify_pull(dest, a.attempt) if dest else ' nothing_to_pull'
    except Exception as e:  # keep partial state; report
        status += ' PULL_FAILED ' + str(e)[:200]
    notify(a.attempt, 'FINISHED ' + status)
    print(status)
    return 0 if rc == 0 and not err and 'FAILED' not in status else 1


def cancel(a):
    d = BASE + '/attempts/' + a.attempt
    script = ('set -e; f=%s/%s.owner.json; touch %s/CANCEL; '
              'read pid pg st < <(python3 -c "import json;r=json.load(open(\'$f\'));print(r[\'pid\'],r[\'pgid\'],r[\'starttime_ticks\'])"); '
              'cur=$(sed "s/.*) //" /proc/$pid/stat | cut -d" " -f20); '
              '[ "$cur" = "$st" ] && kill -TERM -- -$pg && echo terminated || echo no-match') % (d, a.arm, d)
    print(wsl_run('bash', '-s', data=script.encode()).decode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='cmd', required=True)
    r = s.add_parser('run'); r.add_argument('attempt'); r.add_argument('seconds', type=float)
    r.add_argument('lease'); r.add_argument('--src', required=True)
    c = s.add_parser('cancel'); c.add_argument('attempt'); c.add_argument('arm', choices=('sqqwen', 'sqnemo'))
    a = p.parse_args()
    sys.exit(run(a) if a.cmd == 'run' else cancel(a))


if __name__ == '__main__':
    main()
