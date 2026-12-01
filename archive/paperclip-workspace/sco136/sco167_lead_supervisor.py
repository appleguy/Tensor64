"""Native Windows supervisor for the SCO-167 CE control (seed 1996), launched by the Tensor64 Lead.

HOST / UNCLEAN. Runs the pinned old trainer (sha256 ce6a7867...) from the task-private local source closure
with the frozen recipe argv, changing only --compile model -> off (Triton is absent from the pinned runtime).
Fresh admission checks, canonical GPU0 lease (exclusive handle, read/compare/write/fsync/readback), 5 s VRAM sampler.
Adapted from the CEO's sco139 teacher supervisor v2 (same lease protocol)."""
import csv
import ctypes
from ctypes import wintypes
import datetime as dt
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(r'E:\Tensor64\sco167_lead')
REPO = Path(r'E:\Tensor64\sco140_ce_equivalence_v2\source')
DATA = Path(r'E:\Tensor64\sco140_ce_equivalence_v2\data')
TRAINER = Path(r'E:\Tensor64\sco140_ce_equivalence_v3\run\old_trainer.py')
SAVE = Path(r'E:\Tensor64\runs\lightning16k_ce_control_seed1996_20261029')
LEASE = Path(r'\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv')
PYTHON = r'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
GPU = 'GPU-2032d9d2-0a99-8395-db50-f6351549c1e2'
HOLDER = 'SCO-167-lead-ce-seed1996-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%MZ')
PURPOSE = 'Tensor64 CE control seed 1996 (SCO-167); GPU0 only'
DEADLINE = dt.datetime(2026, 10, 29, 18, tzinfo=dt.timezone.utc)
POLICY_SHA = 'cd3824d7e86983cf53897b8767f70b3d3da27c40aa796d3e0d3f57c83fb5cfd5'
PINS = {
    TRAINER: 'ce6a78679a129d4a14f8fb6a542758561c32daf8d365936ac0b876c01fb34b98',
    DATA / 'tokenizer.json': 'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98',
    DATA / 'replays' / 'seed_1996' / 'left.npy': 'd2d99d6b47a3d254cf05bb130d49dcfcca081764724c2158fba8be29cdc87173',
    DATA / 'replays' / 'seed_1996' / 'sha.npy': 'cecc60f45e7e1ff1a2ff2a5f0f932790b5e2cda087ddbdab2f95c5e9f62ec789',
    DATA / 'replays' / 'seed_1996' / 'val.npz': '1bf5e5f2fb66038474c07bc24bf8a5ce3da78f432f805142ffb670cc3683de3c',
    DATA / 'replays' / 'seed_1996' / 'x.npy': 'ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0',
    DATA / 'replays' / 'seed_1996' / 'y.npy': '27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6',
    DATA / 'replays' / 'seed_1996' / 'y_len.npy': 'f7b9ed8c95859b4754b6acbfcddf47e01decb34b75a629f619a14ea63b35a04a',
    REPO / 'experiments' / 'teacher_transfer_v1' / 'lightning16k_moe_engram_rank128_arch_draft_v1.json':
        'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92',
    Path(r'E:\z-home\z-agent\ops\wrx80\gpu_policy.json'): POLICY_SHA,
}
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                              wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
kernel.CreateFileW.restype = wintypes.HANDLE


def now():
    return dt.datetime.now(dt.timezone.utc)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def record(name, value):
    path = ROOT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def lease_update(expected, holder, notes):
    handle = kernel.CreateFileW(str(LEASE), 0xC0000000, 0, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
    with os.fdopen(fd, 'r+b', buffering=0) as f:
        lines = f.read().decode('utf-8-sig').splitlines()
        indexes = [i for i, line in enumerate(lines) if line.split('\t')[0] == '0']
        if len(indexes) != 1:
            raise RuntimeError('GPU0 canonical lease row missing/duplicated')
        i = indexes[0]
        if lines[i].split('\t')[1] != expected:
            raise RuntimeError('GPU0 holder changed: ' + lines[i])
        lines[i] = '\t'.join(['0', holder, PURPOSE if holder != 'free' else '', now().isoformat(), notes])
        f.seek(0)
        f.truncate(0)
        f.write(('\n'.join(lines) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())
    result = LEASE.read_text(encoding='utf-8-sig')
    if not any(line.startswith('0\t' + holder + '\t') for line in result.splitlines()):
        raise RuntimeError('GPU0 canonical lease readback mismatch')
    return result


def smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).strip()


def gpu_compute_users():
    rows = csv.reader(smi('--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader').splitlines())
    return [row for row in rows if len(row) >= 3 and row[0].strip() == GPU and 'python' in row[2].lower()]


def stop_owned_tree(child):
    if child.poll() is None:
        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        child.wait(timeout=30)


def sample_vram(stop, stats):
    with (ROOT / 'ce_vram.jsonl').open('x', encoding='utf-8') as f:
        while not stop.is_set():
            row = {'utc': now().isoformat(), 'gpu': 0, 'uuid': GPU}
            try:
                value = smi('-i', '0', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits')
                mem, util = [int(s.strip()) for s in value.split(',')]
                row.update(memoryUsedMiB=mem, utilGpu=util)
                stats['samples'] += 1
                stats['peakMiB'] = max(stats['peakMiB'], mem)
            except Exception as exc:
                row['error'] = repr(exc)
                stats['errors'] += 1
            f.write(json.dumps(row) + '\n')
            f.flush()
            stop.wait(5)


def admission():
    """Fresh read-only admission, evaluated by this supervisor immediately before the lease."""
    checks = {}
    checks['captured_utc'] = now().isoformat()
    if now() >= DEADLINE:
        raise RuntimeError('Owner cutoff reached')
    for p, want in PINS.items():
        if sha(p) != want:
            raise RuntimeError('Pinned hash mismatch: ' + str(p))
    checks['pins'] = 'PASS: %d pinned files match (trainer, data, tokenizer, arch, policy)' % len(PINS)
    for d in (r'T:\z-scratch\t64q1\queue\pending', r'T:\z-scratch\t64q1\queue\running'):
        p = Path(d)
        if not p.is_dir() or next(p.iterdir(), None) is not None:
            raise RuntimeError('Queue not empty or unreadable: ' + d)
    checks['queues'] = 'PASS: pending and running queues exist and are empty'
    info = [s.strip() for s in smi('-i', '0', '--query-gpu=uuid,utilization.gpu,memory.used,power.limit',
                                   '--format=csv,noheader,nounits').split(',')]
    if info[0] != GPU or int(info[1]) != 0 or int(info[2]) > 512 or float(info[3]) != 350:
        raise RuntimeError('GPU0 identity/idle/policy check failed: ' + repr(info))
    checks['gpu0'] = 'PASS: ' + ','.join(info)
    if gpu_compute_users():
        raise RuntimeError('GPU0 python compute conflict')
    checks['conflict'] = 'PASS: no python compute process on GPU0'
    ps = ("$x=\"*[System[TimeCreated[timediff(@SystemTime) <= 86400000] and ((Provider[@Name='Microsoft-Windows-WHEA-Logger'] "
          "and (Level=1 or Level=2 or EventID=18 or EventID=20 or EventID=46)) or (Provider[@Name='Display'] and EventID=4101) "
          "or (Provider[@Name='nvlddmkm'] and (Level=1 or Level=2)))]]\"; "
          "$e=@(Get-WinEvent -LogName System -FilterXPath $x -MaxEvents 100 -ErrorAction SilentlyContinue); $e.Count")
    n = subprocess.check_output(['pwsh', '-NoLogo', '-NoProfile', '-Command', ps], text=True).strip()
    if n != '0':
        raise RuntimeError('Fatal WHEA/driver events in 24 h: ' + n)
    checks['events'] = 'PASS: 24 h fatal/uncorrected WHEA and driver-reset query returned 0 records'
    if Path(r'E:\Tensor64\runs\PAUSE_ALL').exists():
        raise RuntimeError('PAUSE_ALL present')
    free = shutil.disk_usage(ROOT).free
    if free < 40 * (1 << 30):
        raise RuntimeError('E: reserve check failed: %d' % free)
    checks['disk_pause'] = 'PASS: PAUSE_ALL absent; E: free %.1f GiB' % (free / (1 << 30))
    lease = LEASE.read_text(encoding='utf-8-sig')
    row = [l for l in lease.splitlines() if l.split('\t')[0] == '0']
    if len(row) != 1 or row[0].split('\t')[1] != 'free':
        raise RuntimeError('GPU0 canonical lease is not free: ' + repr(row))
    checks['lease'] = 'PASS: GPU0 row free at capture'
    return checks


def main():
    acquired = False
    child = None
    stop = threading.Event()
    stats = dict(samples=0, peakMiB=0, errors=0)
    sampler = None
    result = {'label': 'UNCLEAN', 'evidence': 'HOST', 'startedAtUtc': now().isoformat(), 'supervisorPid': os.getpid(),
              'holder': HOLDER, 'issue': 'SCO-167'}
    try:
        if (ROOT / 'LAUNCH.json').exists():
            raise RuntimeError('Existing launch; inspect before any retry')
        adm = admission()
        record('admission.json', adm)
        result['admissionSha256'] = sha(ROOT / 'admission.json')
        result['leaseAcquired'] = lease_update('free', HOLDER, 'Lead supervisor PID %d; keep until trainer exits' % os.getpid())
        acquired = True
        info = [s.strip() for s in smi('-i', '0', '--query-gpu=uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits').split(',')]
        if info[0] != GPU or int(info[1]) != 0 or int(info[2]) > 512 or gpu_compute_users():
            raise RuntimeError('Immediate post-lease GPU0 recheck failed: ' + repr(info))
        # Only after the lease is ours: preserve any earlier attempt's directory (never delete evidence), start clean.
        if SAVE.exists():
            kept = SAVE.with_name(SAVE.name + '_preserved_' + now().strftime('%Y%m%dT%H%M%SZ'))
            SAVE.rename(kept)
            result['preservedPriorSaveDir'] = str(kept)
        SAVE.mkdir(parents=True)
        (SAVE / 'train_persona.bin').touch()  # empty: the replay sampler never opens it; skips the persona builder
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=GPU, PYTHONPATH=str(REPO),
                   OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                   PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.8,max_split_size_mb:512')
        argv = [PYTHON, '-u', str(TRAINER),
                '--data-dir', str(DATA), '--save-dir', str(SAVE), '--tokenizer', str(DATA / 'tokenizer.json'),
                '--steps', '1526', '--batch-size', '32', '--seq-len', '256', '--grad-accum', '16',
                '--lr', '0.002', '--lr-schedule', 'wsd', '--wsd-cooldown-frac', '0.1', '--min-lr-frac', '0.1',
                '--warmup', '100', '--weight-decay', '0.1', '--optimizer', 'adamw', '--engram-lr-mult', '5.0',
                '--aux-coef', '0.01', '--qat-start-frac', '0.20', '--qat-bits', '4', '--compile', 'off',
                '--moe-dispatch', 'static', '--finite-guard', 'abort', '--no-persona-eval',
                '--window-replay', str(DATA / 'replays' / 'seed_1996'),
                '--arch-file', str(REPO / 'experiments' / 'teacher_transfer_v1' / 'lightning16k_moe_engram_rank128_arch_draft_v1.json'),
                '--seed', '1996', '--kd-lambda', '0', '--kd-lambda-schedule', 'constant',
                '--log-every', '100', '--val-every', '1000', '--val-seqs', '128',
                '--ckpt-every-minutes', '15', '--latest-generations', '2', '--pause-file', r'E:\Tensor64\runs\PAUSE_ALL']
        result.update(argv=argv, gpuUuid=GPU, supervisorSha256=sha(Path(__file__)),
                      deviation='compile off (frozen recipe: model); Triton unavailable in the pinned runtime',
                      leaseBeforeChild=LEASE.read_text(encoding='utf-8-sig'))
        with (ROOT / 'trainer.stdout.log').open('x', encoding='utf-8') as out, (ROOT / 'trainer.stderr.log').open('x', encoding='utf-8') as err:
            sampler = threading.Thread(target=sample_vram, args=(stop, stats), daemon=True)
            sampler.start()
            child = subprocess.Popen(argv, stdout=out, stderr=err, env=env, cwd=ROOT)
            result.update(childPid=child.pid, launchedAtUtc=now().isoformat())
            record('LAUNCH.json', result)
            print('LAUNCHED ' + json.dumps({k: result[k] for k in ('holder', 'childPid', 'launchedAtUtc', 'admissionSha256')}), flush=True)
            while child.poll() is None:
                if now() >= DEADLINE + dt.timedelta(seconds=30):
                    stop_owned_tree(child)
                    result['forcedAtCutoff'] = True
                    break
                time.sleep(5)
            result['exitCode'] = child.returncode
    except BaseException as exc:
        result['error'] = repr(exc)
        if child is not None and child.poll() is None:
            stop_owned_tree(child)
        raise
    finally:
        stop.set()
        if sampler is not None:
            sampler.join(timeout=15)
        result['vramSampler'] = stats
        if acquired and (child is None or child.poll() is not None) and not gpu_compute_users():
            try:
                result['leaseReleased'] = lease_update(HOLDER, 'free', 'SCO-167 CE exited; ' + str(result.get('exitCode', result.get('error'))))
            except Exception as exc:
                result['leaseReleaseError'] = repr(exc)
        if acquired and 'leaseReleased' not in result:
            result['leaseRetained'] = 'GPU worker may remain; inspect before releasing'
        result['finishedAtUtc'] = now().isoformat()
        record('SUPERVISOR_EXIT.json', result)
        print('FINISHED ' + json.dumps({k: result.get(k) for k in ('exitCode', 'error', 'leaseReleased')}), flush=True)


if __name__ == '__main__':
    main()
