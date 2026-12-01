"""SCO-301 receipt-capable copy of the accepted WRX v6 sequence supervisor.

HOST / UNCLEAN. The admission, exact-event disposition, policy pin, canonical
lease protocol, and sequence behavior remain in place. After admission passes
and the actual lease is acquired/read back, this version emits the v1 admitted
receipt atomically before launching its single GPU job. The task spec must name
issue_id=SCO-301 and the real canonical holder; GPU0/GPU1 UUID/index pairs only.

usage: python gpu_sequence_supervisor_v8_sco301_v1.py <spec.json>
"""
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

from wrx_admitted_receipt_sco301_gpu2_v1 import (
    EVENT_EXCLUSION_AUTHORITY,
    EVENT_RECORD_EXCLUSIONS,
    GPU_UUID_BY_INDEX,
    ISSUE_ID,
    POLICY_SHA256 as WRX_POLICY_SHA256,
    RECEIPT_NAME,
    child_launch_bindings,
    issue_admitted_launch_receipt,
)

LEASE = Path(r'\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv')
POLICY = Path(r'E:\z-home\z-agent\ops\wrx80\gpu_policy.json')
POLICY_SHA = WRX_POLICY_SHA256
RECEIPT_PRODUCER_PATH = Path(__file__).with_name('wrx_admitted_receipt_sco301_gpu2_v1.py')
RECEIPT_PRODUCER_SHA256 = 'ad1f98f49cceee6cdf7bdd170cb71236087a45c916c3ab0eb0e5481f8c3d5cc1'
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


def smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).strip()



def validate_24h_event_payload(payload):
    # The provider query MUST have executed without an unhandled host error.
    # A completely clean Windows System log is a passing observation.
    if not isinstance(payload, dict):
        raise RuntimeError('hardware event query returned no structured result')
    count=payload.get('matched')
    other=payload.get('otherCount')
    if type(count) is not int or type(other) is not int or count < 0 or other < 0:
        raise RuntimeError('hardware event query counts invalid or missing')
    excluded=payload.get('excluded')
    if excluded is None:excluded=[]
    if isinstance(excluded,dict):excluded=[excluded]
    if not isinstance(excluded,list) or len(excluded)+other!=count:
        raise RuntimeError('hardware event query count/provenance mismatch')
    if other:
        raise RuntimeError('unapproved fatal hardware/driver events in rolling 24h')
    if any(not isinstance(x,dict) or
           int(x.get('recordId',-1)) not in EVENT_RECORD_EXCLUSIONS or
           x.get('provider')!='nvlddmkm' or
           int(x.get('eventId',-1))!=153 or
           int(x.get('level',-1))!=2 for x in excluded):
        raise RuntimeError('unrecognized excluded hardware/driver event')
    return excluded

class Wait(Exception):
    pass


class Seq:
    def __init__(self, spec):
        self.spec = spec
        self.root = Path(spec['root'])
        self.gpu = int(spec['gpu_index'])
        self.uuid = spec['gpu_uuid']
        self.holder = spec['holder']
        self.deadline = dt.datetime.fromisoformat(spec['deadline_utc'].replace('Z', '+00:00'))
        self.result = {'label': 'UNCLEAN', 'evidence': 'HOST', 'startedAtUtc': now().isoformat(),
                       'supervisorPid': os.getpid(), 'holder': self.holder, 'jobs': []}
        self.acquired = False
        self.admitted_receipt = None

    def record(self, name, value):
        path = self.root / name
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, path)

    def lease_update(self, expected, holder, notes):
        handle = kernel.CreateFileW(str(LEASE), 0xC0000000, 0, None, 3, 0x80, None)
        if handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        fd = msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY)
        with os.fdopen(fd, 'r+b', buffering=0) as f:
            lines = f.read().decode('utf-8-sig').splitlines()
            idx = [i for i, line in enumerate(lines) if line.split('\t')[0] == str(self.gpu)]
            if len(idx) != 1:
                raise RuntimeError('canonical lease row missing/duplicated')
            i = idx[0]
            if lines[i].split('\t')[1] != expected:
                raise RuntimeError('lease holder changed: ' + lines[i])
            lines[i] = '\t'.join([str(self.gpu), holder, self.spec['purpose'] if holder != 'free' else '', now().isoformat(), notes])
            f.seek(0)
            f.truncate(0)
            f.write(('\n'.join(lines) + '\n').encode())
            f.flush()
            os.fsync(f.fileno())
        text = LEASE.read_text(encoding='utf-8-sig')
        if not any(line.startswith('%d\t%s\t' % (self.gpu, holder)) for line in text.splitlines()):
            raise RuntimeError('lease readback mismatch')
        return text

    def compute_users(self):
        rows = csv.reader(smi('-i', str(self.gpu), '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader').splitlines())
        return [r for r in rows if len(r) >= 3 and r[0].strip() == self.uuid ]

    def admission(self):
        if now() >= self.deadline:
            raise RuntimeError('cutoff reached')
        a = {'captured_utc': now().isoformat()}
        if sha(POLICY) != POLICY_SHA:
            raise RuntimeError('policy hash changed')
        queue_states = []
        for d in (r'T:\z-scratch\t64q1\queue\pending', r'T:\z-scratch\t64q1\queue\running'):
            p = Path(d)
            empty = p.is_dir() and next(p.iterdir(), None) is None
            queue_states.append({'path': d, 'exists': p.is_dir(), 'empty': empty})
            if not empty:
                raise RuntimeError('queue not empty/readable: ' + d)
        row = [l for l in LEASE.read_text(encoding='utf-8-sig').splitlines() if l.split('\t')[0] == str(self.gpu)]
        if len(row) != 1 or row[0].split('\t')[1] != 'free':
            raise Wait('canonical lease not free: ' + repr(row))
        info = [s.strip() for s in smi('-i', str(self.gpu), '--query-gpu=uuid,utilization.gpu,memory.used,power.limit',
                                       '--format=csv,noheader,nounits').split(',')]
        if self.gpu != 2 or info[0] != self.uuid:
            raise RuntimeError('GPU identity failed: ' + repr(info))
        resource_path = Path(__file__).with_name('gpu2_resource_limits.py')
        if sha(resource_path) != 'd90688f3e0b726b643d476ecf30f373e117da35e318c282578c46f4e35f97ece':
            raise RuntimeError('GPU2 resource validator hash changed')
        import gpu2_resource_limits
        temp = smi('-i', str(self.gpu), '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits')
        free_ram = subprocess.check_output(['pwsh','-NoLogo','-NoProfile','-Command',
            '(Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory'], text=True).strip()
        processes = self.compute_users()
        gpu2_resource_limits.validate([*info,temp], free_ram, processes)
        a.update(gpu_temperature_c=temp, free_physical_ram_kib=free_ram, compute_processes=processes)
        exclusion_ids = EVENT_RECORD_EXCLUSIONS
        exclusion_comment = EVENT_EXCLUSION_AUTHORITY
        if sorted(self.spec.get('event_record_exclusions') or []) != exclusion_ids or self.spec.get('event_record_exclusion_authority_comment') != exclusion_comment:
            raise RuntimeError('listed-record event disposition binding missing or broadened')
        ps = ("$x=\"*[System[TimeCreated[timediff(@SystemTime) <= 86400000] and ((Provider[@Name='Microsoft-Windows-WHEA-Logger'] "
              "and (Level=1 or Level=2 or EventID=18 or EventID=20 or EventID=46)) or (Provider[@Name='Display'] and EventID=4101) "
              "or (Provider[@Name='nvlddmkm'] and (Level=1 or Level=2)))]]\"; "
              "$e=@();try{$e=@(Get-WinEvent -LogName System -FilterXPath $x -MaxEvents 100 -ErrorAction Stop)}"
              "catch{if($_.FullyQualifiedErrorId -notlike '*NoMatchingEventsFound*'){throw}}; "
              "$ids=@(1284608,1284691,1284957); $excluded=@($e | Where-Object {$ids -contains $_.RecordId}); $other=@($e | Where-Object {$ids -notcontains $_.RecordId}); "
              "$r=@($excluded | Select-Object @{n='recordId';e={$_.RecordId}},@{n='provider';e={$_.ProviderName}},@{n='eventId';e={$_.Id}},@{n='level';e={$_.Level}},@{n='timeUtc';e={$_.TimeCreated.ToUniversalTime().ToString('o')}}); "
              "[ordered]@{matched=$e.Count;excluded=$r;otherCount=$other.Count}|ConvertTo-Json -Depth 4 -Compress")
        ev = json.loads(subprocess.check_output(['pwsh', '-NoLogo', '-NoProfile', '-Command', ps], text=True).strip())
        excluded = validate_24h_event_payload(ev)
        pause_present = Path(r'E:\Tensor64\runs\PAUSE_ALL').exists()
        if pause_present:
            raise RuntimeError('PAUSE_ALL present')
        free = shutil.disk_usage(self.root).free
        if free < 40 * (1 << 30):
            raise RuntimeError('E: reserve failed')
        a.update(
            gpu=info,
            events='named records excluded (exact ids); 0 other fatal records in 24 h',
            eventExclusions=excluded,
            eventDispositionComment=exclusion_comment,
            event_query_succeeded=True,
            event_record_exclusions=exclusion_ids,
            event_exclusion_authority=exclusion_comment,
            excluded_event_records=excluded,
            other_fatal_event_count=int(ev.get('otherCount', -1)),
            policy_sha256=POLICY_SHA,
            queues=queue_states,
            canonical_lease_before_acquire=row[0],
            pause_present=pause_present,
            e_free_bytes=free,
            e_free_gib=round(free / (1 << 30), 1),
        )
        return a

    def sampler(self, stop, stats, path):
        with open(path, 'x', encoding='utf-8') as f:
            while not stop.is_set():
                row = {'utc': now().isoformat(), 'gpu': self.gpu}
                try:
                    mem, util = [int(s.strip()) for s in smi('-i', str(self.gpu), '--query-gpu=memory.used,utilization.gpu',
                                                             '--format=csv,noheader,nounits').split(',')]
                    row.update(memoryUsedMiB=mem, utilGpu=util)
                    stats['samples'] += 1
                    stats['peakMiB'] = max(stats['peakMiB'], mem)
                except Exception as exc:
                    row['error'] = repr(exc)
                f.write(json.dumps(row) + '\n')
                f.flush()
                stop.wait(float(self.spec.get('sampler_every_s', 5)))

    def run_job(self, job):
        rec = {'name': job['name'], 'kind': job['kind'], 'argv': job['argv'], 'startedAtUtc': now().isoformat()}
        self.result['jobs'].append(rec)
        self.record('SEQUENCE_STATUS.json', self.result)
        if now() >= self.deadline:
            rec['skipped'] = 'cutoff'
            return 1
        env = os.environ.copy()
        env.update(job.get('env', {}))
        if job['kind'] == 'gpu':
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=self.uuid)
            if self.compute_users():
                rec['error'] = 'GPU compute present before job'
                return 1
            if not self.admitted_receipt:
                rec['error'] = 'GPU job has no supervisor-issued admitted receipt'
                return 1
            argv, receipt_env = child_launch_bindings(
                argv=list(job['argv']),
                receipt_path=self.admitted_receipt['path'],
                receipt_sha256=self.admitted_receipt['sha256'],
                supervisor_sha256=self.result['supervisorSha256'],
                spec_sha256=self.result['specSha256'],
                canonical_lease_path=str(LEASE),
                supervisor_pid=os.getpid(),
                gpu_uuid=self.uuid,
            )
            env.update(receipt_env)
        else:
            argv = list(job['argv'])
        for rel in job.get('precreate', []):
            Path(rel).parent.mkdir(parents=True, exist_ok=True)
            Path(rel).touch()
        stop = threading.Event()
        stats = dict(samples=0, peakMiB=0)
        th = None
        out = self.root / (job['name'] + '.stdout.log')
        err = self.root / (job['name'] + '.stderr.log')
        child = None
        try:
            with open(out, 'x', encoding='utf-8') as fo, open(err, 'x', encoding='utf-8') as fe:
                if job['kind'] == 'gpu':
                    th = threading.Thread(target=self.sampler, args=(stop, stats, self.root / (job['name'] + '.vram.jsonl')), daemon=True)
                    th.start()
                child = subprocess.Popen(argv, stdout=fo, stderr=fe, env=env, cwd=job.get('cwd') or str(self.root))
                rec['childPid'] = child.pid
                self.record('SEQUENCE_STATUS.json', self.result)
                while child.poll() is None:
                    if now() >= self.deadline + dt.timedelta(seconds=30):
                        subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'], check=False, timeout=30)
                        rec['forcedAtCutoff'] = True
                        break
                    time.sleep(5)
                rec['exitCode'] = child.wait(timeout=60)
        finally:
            stop.set()
            if th is not None:
                th.join(timeout=15)
            rec['vram'] = stats
            rec['finishedAtUtc'] = now().isoformat()
            for rel in job.get('expect_files', []):
                rec.setdefault('expected', {})[rel] = Path(rel).exists()
            self.record('SEQUENCE_STATUS.json', self.result)
        return rec.get('exitCode', 1)

    def main(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if self.spec.get('issue_id') != ISSUE_ID or not self.holder.startswith('SCO-301-'):
                raise RuntimeError('receipt supervisor requires an explicit SCO-301 run spec and canonical holder')
            if len([job for job in self.spec.get('jobs', []) if job.get('kind') == 'gpu']) != 1:
                raise RuntimeError('receipt supervisor is scoped to exactly one SCO-301 GPU job')
            if self.gpu != 2:
                raise RuntimeError('SCO-301 may lease only physical GPU2')
            if GPU_UUID_BY_INDEX.get(self.gpu) != self.uuid:
                raise RuntimeError('receipt supervisor only permits the pinned WRX GPU2 UUID/index pair')
            producer_sha = sha(RECEIPT_PRODUCER_PATH)
            if producer_sha != RECEIPT_PRODUCER_SHA256:
                raise RuntimeError('versioned admitted-receipt producer module hash mismatch')
            self.result['receiptProducerModuleSha256'] = producer_sha
            if (self.root / 'SEQUENCE_LAUNCH.json').exists():
                raise RuntimeError('existing sequence launch; inspect before any retry')
            for name in ('WRX_ADMISSION_CAPTURE.json', RECEIPT_NAME):
                path = self.root / name
                if path.exists() or path.is_symlink():
                    raise RuntimeError('existing admitted-launch artifact; inspect before any retry: ' + str(path))
            wait_file = self.spec.get('wait_for_file')
            while wait_file and not Path(wait_file).exists():
                if now() >= self.deadline:
                    raise RuntimeError('cutoff while waiting for ' + wait_file)
                time.sleep(30)
            while True:
                try:
                    self.result['admission'] = self.admission()
                    break
                except Wait as w:
                    self.result['lastWait'] = str(w)
                    if now() >= self.deadline:
                        raise RuntimeError('cutoff while waiting: ' + str(w))
                    time.sleep(30)
            self.result['leaseAcquired'] = self.lease_update('free', self.holder, 'Lead sequence PID %d' % os.getpid())
            self.acquired = True
            self.result['supervisorSha256'] = sha(Path(__file__))
            self.result['specSha256'] = sha(Path(sys.argv[1]))
            self.admitted_receipt = issue_admitted_launch_receipt(
                root=self.root,
                spec=self.spec,
                admission=self.result['admission'],
                lease_text=self.result['leaseAcquired'],
                supervisor_sha256=self.result['supervisorSha256'],
                spec_sha256=self.result['specSha256'],
                producer_module_sha256=producer_sha,
            )
            self.result['admittedReceipt'] = {
                'schema': 'tensor64-wrx-admitted-launch-v1',
                'path': str(self.admitted_receipt['path']),
                'sha256': self.admitted_receipt['sha256'],
                'capturePath': str(self.admitted_receipt['capture_path']),
                'captureSha256': self.admitted_receipt['capture_sha256'],
            }
            self.record('SEQUENCE_LAUNCH.json', self.result)
            print('LAUNCHED ' + json.dumps({'holder': self.holder, 'admission': self.result['admission']['captured_utc']}), flush=True)
            for job in self.spec['jobs']:
                if job['kind'] == 'gpu':
                    adm = self.admission_recheck_gpu()
                    self.result.setdefault('rechecks', []).append(adm)
                code = self.run_job(job)
                print('JOB %s exit %s' % (job['name'], code), flush=True)
                if code != 0 and job.get('stop_on_failure'):
                    self.result['stoppedAfter'] = job['name']
                    break
        except BaseException as exc:
            self.result['error'] = repr(exc)
            raise
        finally:
            if self.acquired:
                try:
                    if not self.compute_users():
                        self.result['leaseReleased'] = self.lease_update(self.holder, 'free', 'sequence finished: ' + self.holder)
                    else:
                        self.result['leaseRetained'] = 'GPU compute remains; inspect'
                except Exception as exc:
                    self.result['leaseReleaseError'] = repr(exc)
            self.result['finishedAtUtc'] = now().isoformat()
            self.record('SEQUENCE_EXIT.json', self.result)
            print('FINISHED', flush=True)

    def admission_recheck_gpu(self):
        time.sleep(8)
        info = [s.strip() for s in smi('-i', str(self.gpu), '--query-gpu=uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits').split(',')]
        if info[0] != self.uuid or int(info[2]) > 1500:
            raise RuntimeError('between-job GPU recheck failed: ' + repr(info))
        if Path(r'E:\Tensor64\runs\PAUSE_ALL').exists():
            raise RuntimeError('PAUSE_ALL present between jobs')
        return {'utc': now().isoformat(), 'gpu': info}


if __name__ == '__main__':
    Seq(json.load(open(sys.argv[1], encoding='utf-8'))).main()
