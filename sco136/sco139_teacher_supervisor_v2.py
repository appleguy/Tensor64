"""Native Windows supervisor: pinned SCO-139 command, canonical lease, durable logs."""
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
import time
import threading
import csv

ROOT = Path(r'E:\Tensor64\sco139')
LEASE = Path(r'\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv')
PYTHON = r'E:\z-build\venv-teacher-bakeoff\Scripts\python.exe'
GPU = 'GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
HOLDER = 'SCO-139-ceo-v2-20261029T0919Z'
DEADLINE = dt.datetime(2026, 10, 29, 18, tzinfo=dt.timezone.utc)
POLICY_SHA = 'cd3824d7e86983cf53897b8767f70b3d3da27c40aa796d3e0d3f57c83fb5cfd5'
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                              wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
kernel.CreateFileW.restype = wintypes.HANDLE

def now():
    return dt.datetime.now(dt.timezone.utc)

def sha(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()

def record(name, value):
    path = ROOT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def lease_update(expected, holder, notes):
    # Same exclusive CreateFileW/read-compare-write/fsync/readback protocol as SCO-67.
    handle = kernel.CreateFileW(str(LEASE), 0xC0000000, 0, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
    with os.fdopen(fd, 'r+b', buffering=0) as f:
        lines = f.read().decode('utf-8-sig').splitlines()
        indexes = [i for i, line in enumerate(lines) if line.split('\t')[0] == '1']
        if len(indexes) != 1:
            raise RuntimeError('GPU1 canonical lease row missing/duplicated')
        i = indexes[0]
        if lines[i].split('\t')[1] != expected:
            raise RuntimeError('GPU1 holder changed: ' + lines[i])
        lines[i] = '\t'.join(['1', holder, 'LFM2.5-8B train target qualification/cache' if holder != 'free' else '', now().isoformat(), notes])
        f.seek(0)
        f.truncate(0)
        f.write(('\n'.join(lines) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())
    result = LEASE.read_text(encoding='utf-8-sig')
    if not any(line.startswith('1\t' + holder + '\t') for line in result.splitlines()):
        raise RuntimeError('GPU1 canonical lease readback mismatch')
    return result

def smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).strip()

def active_python_gpu_users():
    rows = csv.reader(smi('--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader').splitlines())
    return [row for row in rows if len(row) >= 3 and row[0].strip() == GPU and 'python' in row[2].lower()]

def stop_owned_tree(child):
    if child.poll() is None:
        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        child.wait(timeout=30)

def sample_vram(stop, stats):
    with (ROOT / 'cache8_v2.vram.jsonl').open('x', encoding='utf-8') as f:
        while not stop.is_set():
            row = {'utc': now().isoformat(), 'gpu': 1, 'uuid': GPU}
            try:
                value = smi('-i', '1', '--query-gpu=memory.used', '--format=csv,noheader,nounits')
                row['memoryUsedMiB'] = int(value)
                stats['samples'] += 1
                stats['peakMiB'] = max(stats['peakMiB'], row['memoryUsedMiB'])
            except Exception as exc:
                row['error'] = repr(exc)
                stats['errors'] += 1
            f.write(json.dumps(row) + '\n'); f.flush()
            stop.wait(1)

def prelaunch():
    if now() >= DEADLINE:
        raise RuntimeError('Owner cutoff reached')
    if (ROOT / 'LAUNCH_v2.json').exists() or (ROOT / 'cache8_v2' / 'MANIFEST.json').exists():
        raise RuntimeError('Existing launch/output; inspect before any retry')
    admission = json.loads((ROOT / 'admission_v2.json').read_text())
    age = (now() - dt.datetime.fromisoformat(admission['capturedAtUtc'].replace('Z', '+00:00'))).total_seconds()
    if not 0 <= age <= 300 or not admission['checks'] or not all(str(v).startswith('PASS') for v in admission['checks'].values()):
        raise RuntimeError('Admission stale or failed')
    expected = {
        ROOT / 'source_bundle_v2' / 'SHA256SUMS': 'd2f8d00c96aebf8491ddb6334c4616c29b0e3bd2135ac53acc991e2a7ae1b443',
        ROOT / 'source_bundle_v2' / 'lfm25_distillation_cache_v1.py': 'b4275ca3ee2716af442c7c468dba38159e6038dee74c2ee982562b60136703fd',
        ROOT / 'packet' / 'PLAN.json': 'd38aeb5ded1d832db0344b87888272008bb0f3d0c48df2cd542866c8d1adc0ff',
        ROOT / 'packet' / 'SHA256SUMS': '00913e641445df7ed514d361095664cb6f5088e1b113cadf849c5a3d0362c7aa',
        ROOT / 'models' / 'LFM2.5-8B-A1B-Base' / 'SCO139_WEIGHTS_VERIFIED.json': 'a4608b055b359acdaed188e7cd7f38d1180eb3452af8314b521835d3acfb43ab',
        ROOT / 'models' / 'LFM2.5-8B-A1B-Base' / 'tokenizer.json': 'c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689',
        Path(r'E:\z-home\z-agent\ops\wrx80\gpu_policy.json'): POLICY_SHA,
    }
    for path, want in expected.items():
        if sha(path) != want:
            raise RuntimeError('Pinned hash mismatch: ' + str(path))
    info = smi('-i', '1', '--query-gpu=uuid,utilization.gpu,memory.used,power.limit', '--format=csv,noheader,nounits').split(',')
    info = [s.strip() for s in info]
    if info[0] != GPU or int(info[1]) != 0 or int(info[2]) > 512 or float(info[3]) != 350:
        raise RuntimeError('GPU1 identity/idle/policy recheck failed: ' + repr(info))
    if (Path(r'E:\Tensor64\runs\PAUSE_ALL').exists() or shutil.disk_usage(ROOT).free < 40 * (1 << 30)):
        raise RuntimeError('Pause or reserve check failed')
    return admission

def main():
    acquired = False
    child = None
    stop = threading.Event()
    stats = dict(samples=0, peakMiB=0, errors=0)
    sampler = None
    result = {'label': 'UNCLEAN', 'evidence': 'HOST', 'startedAtUtc': now().isoformat(), 'supervisorPid': os.getpid()}
    try:
        prelaunch()
        if active_python_gpu_users():
            raise RuntimeError("GPU1 Python compute conflict")
        adm = ROOT / 'admission_v2.json'
        adm_sha = sha(adm)
        result['leaseAcquired'] = lease_update('free', HOLDER, 'CEO native supervisor PID ' + str(os.getpid()))
        acquired = True
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=GPU)
        argv = [PYTHON, '-u', str(ROOT / 'source_bundle_v2' / 'lfm25_distillation_cache_v1.py'),
                '--packet', str(ROOT / 'packet'), '--model-dir', str(ROOT / 'models' / 'LFM2.5-8B-A1B-Base'),
                '--out', str(ROOT / 'cache8_v2'), '--admission', str(adm), '--admission-sha256', adm_sha,
                '--weights-receipt', str(ROOT / 'models' / 'LFM2.5-8B-A1B-Base' / 'SCO139_WEIGHTS_VERIFIED.json'),
                '--source-bundle', str(ROOT / 'source_bundle_v2' / 'SHA256SUMS'), '--pause-file', r'E:\Tensor64\runs\PAUSE_ALL']
        result.update(admissionSha256=adm_sha, argv=argv, gpuUuid=GPU, holder=HOLDER,
                      supervisorSha256=sha(Path(__file__)), leaseBeforeChild=LEASE.read_text(encoding='utf-8-sig'))
        with (ROOT / 'cache8_v2.stdout').open('x', encoding='utf-8') as out, (ROOT / 'cache8_v2.stderr').open('x', encoding='utf-8') as err:
            sampler = threading.Thread(target=sample_vram, args=(stop, stats), daemon=True)
            sampler.start()
            child = subprocess.Popen(argv, stdout=out, stderr=err, env=env, cwd=ROOT)
            result.update(childPid=child.pid, launchedAtUtc=now().isoformat())
            record('LAUNCH_v2.json', result)
            print('LAUNCHED ' + json.dumps(result), flush=True)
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
        result["vramSampler"] = stats
        # The Windows venv launcher may have native children: retain the lease if compute remains.
        if acquired and (child is None or child.poll() is not None) and not active_python_gpu_users():
            result['leaseReleased'] = lease_update(HOLDER, 'free', 'SCO-139 exited; ' + str(result.get('exitCode', result.get('error'))))
        if acquired and 'leaseReleased' not in result:
            result['leaseRetained'] = 'GPU worker may remain; inspect before releasing'
        result['finishedAtUtc'] = now().isoformat()
        record('SUPERVISOR_EXIT_v2.json', result)
        print('FINISHED ' + json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
