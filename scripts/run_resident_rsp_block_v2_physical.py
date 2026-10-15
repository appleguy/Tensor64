#!/usr/bin/env python3
"""One guarded resident-RSP ROM run, passive completion, and strict SRAM capture.

Own the standard nonblocking SC64 lock through upload, execution and capture.
Reuse sc64_live's transport/capture; never poll AUX or SRAM while guest runs.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import json
import os
import select
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sc64_live as live
from sc64_lock import sc64_session
from experiments.t64_quality.verify_resident_rsp_block_physical_sram_v2 import (
    _verify_manifest,verify,
)

class Tee:
    def __init__(self,stream,file):self.stream,self.file=stream,file
    def write(self,s):self.stream.write(s);self.file.write(s);self.flush();return len(s)
    def flush(self):self.stream.flush();self.file.flush()

def wait_for_guest_save(proc, timeout, cancel_file, log, emit=print):
    """Read raw pipe chunks: TextIO.readline buffering can hide queued lines.

    Returns (terminal line, cancelled). Timeout/EOF is not completion and never
    authorizes SRAM access. Partial output is retained even without a newline.
    """
    deadline=time.monotonic()+timeout
    pending=''
    terminal=None
    cancelled=False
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
            if 'T64BENCH,SAVE_DMA_COMPLETE,' in line:
                terminal=line.strip();break
        if terminal is not None:break
    return terminal,cancelled

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--port')
    p.add_argument('--timeout',type=float,default=60)
    p.add_argument('--capture-staged',action='store_true',help='listen after a physical console Reset; do not upload or send AUX')
    p.add_argument('--staged-upload-receipt',type=Path)
    p.add_argument('--cancel-file',type=Path,help='operator-wait cancellation sentinel; never resets console')
    p.add_argument('--wait-lock',type=float,default=300.0,help='seconds to wait for lock if held')
    a=p.parse_args()
    if not 0<a.timeout<=(900 if a.capture_staged else 120):raise SystemExit('timeout must be positive and bounded')
    live.guard()
    build=a.build.resolve();out=a.output.resolve()
    rom=build/'resident_block_rsp_v2.z64';elf=build/'resident_block_rsp_v2.elf'
    manifest=build/'manifest.json';meta=json.loads(manifest.read_text())
    build_id,rom_sha=_verify_manifest(meta,rom,elf)
    if out.exists():raise SystemExit('Evidence directory is create-only')
    with sc64_session(
        'resident-rsp-block-v2 upload/run/capture',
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
                cp=live.deployer_cmd(port,['upload','--reboot','--save-type','sram','--no-shadow',str(rom)],timeout=20)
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
            report=verify(out/'capture/telemetry.sav',rom,manifest,elf)
            (out/'resident_rsp_strict.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
            receipt['status']=report['status'];receipt['sram_sha256']=report['sram_sha256']
            receipt['physical_measurement_taken']=True
            receipt['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat();save()
            totals=report['totals_raw_ticks_and_nominal_ms']
            print(json.dumps({'status':report['status'],'ROM_SHA256':rom_sha,
                'SRAM_SHA256':report['sram_sha256'],'variants':totals,'evidence':str(out)},indent=2),flush=True)
        except Exception as e:
            if out.is_dir() and 'receipt' in locals():
                receipt['error']=str(e);receipt['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
                if receipt.get('status')=='starting':receipt['status']='failed'
                save()
            raise
        finally:
            live.terminate_child(proc)

if __name__=='__main__':main()
