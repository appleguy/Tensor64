#!/usr/bin/env python3
"""One guarded e2e decoder ROM run, passive completion, and strict SRAM capture.

Own the standard nonblocking SC64 lock through upload, execution and capture.
Reuse sc64_live's transport/capture; never poll AUX or SRAM while guest runs.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import json
import os
import re
import select
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sc64_live as live
from sc64_lock import sc64_session
from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify

class Tee:
    def __init__(self,stream,file):self.stream,self.file=stream,file
    def write(self,s):self.stream.write(s);self.file.write(s);self.flush();return len(s)
    def flush(self):self.stream.flush();self.file.flush()

class GuestCrash(RuntimeError):
    """The guest reported a typed crash (crash_recovery.c) before completion."""

CRASH_GRACE_SECONDS=12.0  # 8 s guest AUX poll window plus its dump and reboot line

def wait_for_guest_save(proc, timeout, cancel_file, log, emit=print):
    """Read raw pipe chunks: TextIO.readline buffering can hide queued lines.

    Returns (terminal line, cancelled). Timeout/EOF is not completion and never
    authorizes SRAM access. Partial output is retained even without a newline.
    A guest T64BENCH,CRASH line raises GuestCrash once the guest's auto-reboot
    line (or a short grace period) has been logged, instead of waiting out the
    session while the crashed ROM reboots and crashes again.
    """
    deadline=time.monotonic()+timeout
    pending=''
    terminal=None
    cancelled=False
    crash=None
    while time.monotonic()<deadline:
        if cancel_file is not None and cancel_file.exists():
            cancelled=True;break
        ready,_,_=select.select([proc.stdout.fileno()],[],[],
            max(0,min(0.25,deadline-time.monotonic())))
        if not ready:
            if proc.poll() is not None:break
            continue
        chunk=os.read(proc.stdout.fileno(),65536)
        if not chunk:break
        text=chunk.decode('utf-8',errors='replace')
        log.write(text);log.flush();emit(text,end='',flush=True)
        pending+=text
        while '\n' in pending:
            line,pending=pending.split('\n',1)
            # An incomplete evidence flush emits RUN; it does not authorize
            # a host SRAM read. Only the final complete-DONE save may do so.
            if re.fullmatch(r'T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=[1-9][0-9]*',line.strip()):
                terminal=line.strip();break
            if crash is None and line.strip().startswith('T64BENCH,CRASH,'):
                crash=line.strip()
                deadline=min(deadline,time.monotonic()+CRASH_GRACE_SECONDS)
            elif crash is not None and line.strip().startswith('T64BENCH,CRASH_AUTO_REBOOT'):
                raise GuestCrash(crash)
        if terminal is not None:break
    if crash is not None and terminal is None:
        raise GuestCrash(crash)
    return terminal,cancelled

def idle_count_calibrate(out, duration=20.0, samples=9):
    """Calibrate guest CP0 Count vs host monotonic over AUX COUNT while the e2e ROM idles after completion (lock held).

    No schema-19 control payload exists for this ROM family, so hardware_identity is not bound; the artifact records the
    ROM it was taken against. A failure here never invalidates the already-captured measurement."""
    import time
    device=live.choose_serial_device(None);interval=duration/(samples-1);rows=[]
    with live.RawSC64Serial(device,1.5) as link:
        link.resync();t0=time.monotonic()
        for i in range(samples):
            rem=t0+interval*i-time.monotonic()
            if rem>0:time.sleep(rem)
            r=link.aux(live.AUX_COUNT,require_echo=False)
            if not r['command_complete'] or r['echo'] is None:raise RuntimeError(f'AUX COUNT sample {i} failed')
            rows.append({'count':int(r['echo']),'host_start_ns':int(r['host_start_ns']),'host_end_ns':int(r['host_end_ns'])})
    art=live.count_calibration_artifact(rows,serial_device=device,hardware_identity={'source':'e2e decoder ROM idle after completion; not schema-19 bound'})
    (out/'count_calibration.json').write_text(json.dumps(art,indent=2,sort_keys=True)+'\n')
    return art['fit']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--port')
    p.add_argument('--expected',type=Path,required=True,help='simulator expected-output JSON')
    p.add_argument('--timeout',type=float,default=900)
    p.add_argument('--count-calibrate',action='store_true',help='after capture, inside the same lock, run idle AUX Count calibration')
    p.add_argument('--capture-staged',action='store_true',help='listen after a physical console Reset; do not upload or send AUX')
    p.add_argument('--staged-upload-receipt',type=Path)
    p.add_argument('--cancel-file',type=Path,help='operator-wait cancellation sentinel; never resets console')
    p.add_argument('--wait-lock',type=float,default=0,help='seconds to wait for lock if held')
    a=p.parse_args()
    if not 0<a.timeout<=1800:raise SystemExit('timeout must be positive and bounded')
    live.guard()
    build=a.build.resolve();out=a.output.resolve()
    rom=build/'e2e_decoder_v1.z64';elf=build/'e2e_decoder_v1.elf'
    manifest=build/'manifest.json';meta=json.loads(manifest.read_text())
    build_id,rom_sha=meta['rom_build_id'],meta['rom_sha256']
    import hashlib
    if hashlib.sha256(rom.read_bytes()).hexdigest()!=rom_sha:raise SystemExit('ROM SHA mismatch')
    if out.exists():raise SystemExit('Evidence directory is create-only')
    with sc64_session(
        'e2e-decoder-v1 upload/run/capture',
        wait_timeout=a.wait_lock,
        hold_timeout=a.timeout + 300.0,
        preflight_ping=not a.capture_staged,
        teardown_reboot=not a.capture_staged,
    ) as session:
        proc=None
        try:
            out.mkdir(parents=True,exist_ok=False)
            for f in (rom,elf,manifest):shutil.copyfile(f,out/f.name)
            receipt={'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                     'rom_sha256':rom_sha,'rom_build_id':build_id,
                     'sc64_lock':'/tmp/tensor64-sc64-supervisor.lock',
                     'physical_upload_performed':False,'physical_measurement_taken':False,
                     'passive_completion_observed':False,'status':'starting',
                     'AUX_or_SRAM_polled_during_execution':False}
            def save():
                (out/'run_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            save();port=live.choose_port(a.port);receipt['port']=port
            if a.capture_staged:
                if a.staged_upload_receipt is None:raise RuntimeError('staged mode requires the earlier upload receipt')
                earlier=json.loads(a.staged_upload_receipt.read_text())
                if (earlier.get('physical_upload_performed') is not True or earlier.get('rom_sha256')!=rom_sha
                        or earlier.get('port')!=port):raise RuntimeError('staged upload identity/device differs')
                receipt['staged_upload_receipt']=str(a.staged_upload_receipt.resolve());save()
                print('Expected ROM already uploaded; SC64 lock held. Waiting for physical console Reset/power-on.',flush=True)
            else:
                print('ROM identity verified; SC64 lock held. Uploading '+build_id,flush=True)
                cp=live.deployer_cmd(port,['upload','--reboot','--save-type','sram','--no-shadow',str(rom)],timeout=180)
                (out/'upload.log').write_text(cp.stdout+cp.stderr);live.print_cp(cp)
                receipt['upload_exit']=cp.returncode;receipt['physical_upload_performed']=cp.returncode==0;save()
                if cp.returncode:raise RuntimeError('SC64 upload failed')
            print('Listening passively for the guest durable-save completion; no AUX/SRAM polling.',flush=True)
            proc=live.debug_process(port)
            with (out/'guest_usb.log').open('w') as log:
                terminal,cancelled=wait_for_guest_save(proc,a.timeout,a.cancel_file,log)
            if cancelled:receipt['status']='operator_wait_cancelled_no_capture'
            live.terminate_child(proc);proc=None
            receipt['terminal_usb_line']=terminal
            receipt['passive_completion_observed']=terminal is not None;save()
            if terminal is None:
                if receipt.get('status')!='operator_wait_cancelled_no_capture':receipt['status']='timeout_no_capture'
                save()
                raise RuntimeError('No terminal guest signal; SRAM was NOT scraped and no automatic reset attempted')
            print('Guest has left timed execution; capturing durable SRAM.',flush=True)
            with (out/'capture.log').open('w') as log:
                with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                    rc=live.capture(port,out/'capture',elf)
            receipt['capture_exit']=rc;receipt['physical_capture_performed']=True;save()
            report=verify(out/'capture/telemetry.sav',rom,manifest,elf,a.expected,allow_legacy_fixture=True)
            (out/'e2e_strict.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
            receipt['status']=report['status'];receipt['sram_sha256']=report['sram_sha256']
            receipt['physical_measurement_taken']=True
            receipt['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat();save()
            if a.count_calibrate:
                try:
                    fit=idle_count_calibrate(out);receipt['count_calibration']={k:fit[k] for k in ('ticks_per_second_estimate','ticks_per_second_lower_bound','ticks_per_second_upper_bound','estimate_ppm_from_nominal','accepted_for_seconds_conversion')};save()
                    print('count_calibration',json.dumps(receipt['count_calibration']),flush=True)
                except Exception as e:
                    receipt['count_calibration_error']=str(e);save();print('count calibration failed (measurement unaffected): '+str(e),flush=True)
            print(json.dumps({'status':report['status'],'ROM_SHA256':rom_sha,'SRAM_SHA256':report['sram_sha256'],'tokens_per_s':report['tokens_per_s'],'evidence':str(out)},indent=2),flush=True)
        except Exception as e:
            if out.is_dir() and 'receipt' in locals():
                receipt['error']=str(e);receipt['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
                if receipt.get('status')=='starting':receipt['status']='failed'
                save()
            raise
        finally:
            live.terminate_child(proc)

if __name__=='__main__':main()
