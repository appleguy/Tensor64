#!/usr/bin/env python3
"""One-shot owner-authorized inactive GPU2 standing-lease retirement with CAS."""
import ctypes,hashlib,json,msvcrt,os,subprocess
from ctypes import wintypes
from datetime import datetime,timezone
from pathlib import Path
R=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\gpu2-lease-retirement-20261101")
LEASE=Path(r"\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv")
UUID="GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
OLD=b"2\twrx-lead\t3090 / GLM, not covered by the t64-training grant\t\t"
def sha(x):return hashlib.sha256(x).hexdigest()
def cmd(argv):
    return subprocess.run(argv,text=True,capture_output=True,check=True,timeout=20).stdout.strip()
def preflight():
    rows=cmd(["nvidia-smi","-i","2","--query-gpu=uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"]).splitlines()
    if len(rows)!=1:raise RuntimeError("GPU2 identity query row count invalid")
    values=[x.strip() for x in rows[0].split(",")]
    if values[0]!=UUID or int(values[1])!=0 or int(values[2])!=0:
        raise RuntimeError("GPU2 not physically idle or UUID drift")
    users=cmd(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,process_name","--format=csv,noheader"])
    if UUID in users:raise RuntimeError("GPU2 has a CUDA compute process")
    ps=r"""$ErrorActionPreference='Stop';$task=Get-ScheduledTask -TaskName 'WRX-GLMEngine';
$x=[xml](Export-ScheduledTask -TaskName 'WRX-GLMEngine');
$c=@(Get-NetTCPConnection -LocalPort 19201 -State Listen -ErrorAction SilentlyContinue);
[pscustomobject]@{State=$task.State.ToString();Triggers=@($x.Task.Triggers.ChildNodes | Where-Object {$_ -is [System.Xml.XmlElement]}).Count;Listeners=$c.Count}|ConvertTo-Json -Compress"""
    task=json.loads(cmd(["pwsh","-NoProfile","-NonInteractive","-Command",ps]))
    if task["State"]=="Running" or task["Triggers"]!=0 or task["Listeners"]!=0:
        raise RuntimeError("GLM engine active or has a scheduled trigger")
    for q in (Path(r"T:\z-scratch\t64q1\queue\pending"),Path(r"T:\z-scratch\t64q1\queue\running")):
        if not q.is_dir() or any(q.iterdir()):
            raise RuntimeError("GPU training queue missing or occupied")
    if Path(r"E:\Tensor64\runs\PAUSE_ALL").exists():
        raise RuntimeError("PAUSE_ALL blocks lease mutation")
    return task
def release(task):
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    k.CreateFileW.restype=wintypes.HANDLE
    handle=k.CreateFileW(str(LEASE),0xC0000000,0,None,3,0x80,None)
    if handle is None or handle==ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd=msvcrt.open_osfhandle(handle,os.O_RDWR|os.O_BINARY)
    timestamp=datetime.now(timezone.utc).isoformat()
    nextrow=("2\tfree\t\t"+timestamp+"\towner-authorized release of idle standing wrx-lead GLM 3090 reservation; future jobs require a new lease").encode()
    with os.fdopen(fd,"r+b",buffering=0) as f:
        before=f.read(); lines=before.splitlines(keepends=True)
        matched=[i for i,row in enumerate(lines) if row.startswith(b"2\t")]
        if len(matched)!=1 or lines[matched[0]].rstrip(b"\r\n")!=OLD:
            raise ValueError("canonical row is no longer exact undated wrx-lead standing reservation")
        if sum(x.startswith(b"0\t") for x in lines)!=1 or sum(x.startswith(b"1\t") for x in lines)!=1:
            raise ValueError("other GPU lease rows missing/ambiguous")
        i=matched[0];oldline=lines[i]
        if not oldline.endswith(b"\n"):raise ValueError("GPU2 lease has no newline")
        newline=b"\r\n" if oldline.endswith(b"\r\n") else b"\n"
        lines[i]=nextrow+newline;new=b"".join(lines)
        backup=R/"CANONICAL_LEASE_BEFORE.tsv"
        with backup.open("xb") as b:b.write(before)
        if backup.read_bytes()!=before:raise IOError("backup verification failed")
        f.seek(0);f.truncate(0);f.write(new);f.flush();os.fsync(f.fileno())
    after=LEASE.read_bytes()
    if after!=new:raise IOError("lease CAS readback changed concurrently; inspect")
    if before.replace(oldline,lines[i],1)!=after:
        raise AssertionError("non-GPU2 rows were modified")
    receipt={"schema":"tensor64-idle-gpu2-standing-lease-retirement-v1",
       "owner_authorization":"2026-11-01: investigate GPU2 unused old lease; fix if stale",
       "physical_gpu_index":2,"gpu2_uuid":UUID,
       "old_holder":"wrx-lead","new_holder":"free",
       "old_row":OLD.decode(),"new_row":nextrow.decode(),
       "full_before_sha256":sha(before),"full_after_sha256":sha(after),
       "previous_full_lease_backup":"CANONICAL_LEASE_BEFORE.tsv",
       "gpu2_vram_used_mib":0,"gpu2_utilization_pct":0,"gpu2_active_compute_processes":0,
       "legacy_GLM_task":"WRX-GLMEngine","legacy_GLM_task_state":task["State"],
       "legacy_GLM_task_trigger_count":task["Triggers"],"legacy_GLM_port19201_listeners":task["Listeners"],
       "gpu0_gpu1_unchanged":True,"processes_killed":0,"tasks_disabled":0,
       "gpu2_requires_fresh_lease_for_future_GLMorTensor64":True,
       "preserved_previous_intentional_oct31_handoffs":True,"released_utc":timestamp}
    dest=R/"GPU2_RELEASE_RECEIPT.json"
    with dest.open("x") as s:json.dump(receipt,s,indent=2,sort_keys=True)
    if json.loads(dest.read_text())!=receipt:raise IOError("receipt readback differs")
    return {"status":"RELEASED","receipt_sha256":sha(dest.read_bytes()),
            "before_sha256":sha(before),"after_sha256":sha(after),
            "gpu2_holder":"free","others_unchanged":True}
if __name__=="__main__":
    if (R/"GPU2_RELEASE_RECEIPT.json").exists():raise FileExistsError("already released, refuse duplicate")
    print(json.dumps(release(preflight())))
