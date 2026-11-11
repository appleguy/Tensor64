#!/usr/bin/env python3
"""One bounded, independently verified physical graphics probe session.

Never invoked by a host test or ROM build. Caller checks/reserves SC64 under
T64_SC64_RESERVATION_NAME and passes a create-only private capture directory.
Session manager exclusively acquires console and parks on every exit.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'benchmarks/n64/graphics_interleave_probe'))
import sc64_live as live
from sc64_lock import sc64_session, require_rom_status
from verify_capture import verify

ROM=ROOT/'benchmarks/n64/graphics_interleave_probe/t64_graphics_interleave.z64'
ROM_SHA='b91de02a1fbf198467fcf8861b0bdb79946b499d456d2bd0350a5c086c470ad6'
FROZEN_SHA='a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545'
FROZEN=ROOT/'codesign/graphics_interleave_v1/predictions_frozen_v1.json'
EXPECTED=ROOT/'benchmarks/n64/graphics_interleave_probe/expected_data.json'

def sha(p:Path):return hashlib.sha256(p.read_bytes()).hexdigest()

def read_guest_lines(proc,deadline_seconds:float):
    """No background polls. Hard bounded in real elapsed seconds."""
    fd=proc.stdout.fileno()
    end=time.monotonic()+deadline_seconds
    raw=bytearray()
    done=False;idle=False
    while time.monotonic()<end:
        if proc.poll() is not None:break
        readable,_,_=select.select([fd],[],[],min(1.,max(.01,end-time.monotonic())))
        if not readable:continue
        chunk=os.read(fd,65536)
        if not chunk:break
        raw.extend(chunk)
        if len(raw)>4*1024*1024:raise RuntimeError('USB log overflow')
        tail=raw[-8192:]
        if b'T64GFX,DONE,' in tail:done=True
        if b'T64GFX,AUX_IDLE,' in tail:idle=True
        if done and idle:break
    return bytes(raw),done,idle

def normalize_log(raw:bytes)->str:
    lines=[]
    for line in raw.decode('utf-8','replace').splitlines():
        ix=line.find('T64GFX,')
        if ix>=0:lines.append(line[ix:])
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--timeout',type=float,default=150.)
    args=p.parse_args()
    if not 10<=args.timeout<=180:raise ValueError('session timeout 10..180s')
    if os.environ.get('T64_SC64_RESERVATION_NAME')!='chatgpt-232a':
        raise ValueError('requires T64_SC64_RESERVATION_NAME=chatgpt-232a')
    live.guard()
    if sha(ROM)!=ROM_SHA:raise ValueError('ROM digest drift before console use')
    require_rom_status(ROM)
    if sha(FROZEN)!=FROZEN_SHA:raise ValueError('frozen predictions drift')
    pred=json.loads(FROZEN.read_text());exp=json.loads(EXPECTED.read_text())
    if len(pred['probe_cases'])!=18 or len(exp['cases'])!=18:raise ValueError('wrong 18-case matrix')
    out=args.output.expanduser()
    if out.exists():raise ValueError('create-only capture directory exists')
    out.mkdir(parents=True,exist_ok=False)
    receipt={'schema':'t64_graphics_probe_physical_session_v1','status':'starting',
             'start_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
             'rom_sha256':ROM_SHA,'frozen_sim_sha256':FROZEN_SHA,
             'evidence':'MEASURED-PHYS only after strict verification',
             'physical_upload_performed':False,'physical_measurement_taken':False}
    def save():
        (out/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    save()
    shutil.copyfile(ROM,out/'t64_graphics_interleave.z64')
    proc=None
    try:
        with sc64_session('t64 graphics interleave 18 frozen probe cases',
                          wait_timeout=90.,hold_timeout=args.timeout+50,
                          preflight_ping=True,teardown_reboot=True) as session:
            try:
                port=live.choose_port()
                receipt['port']=port;save()
                cp=subprocess.run([str(live.DEPLOYER),'-p',port,'upload','--reboot','--no-shadow',str(ROM)],
                                  input='',capture_output=True,text=True,timeout=100,check=False)
                (out/'upload.log').write_text(cp.stdout+'\n'+cp.stderr)
                if cp.returncode:raise RuntimeError(f'upload failed rc={cp.returncode}')
                receipt['physical_upload_performed']=True;receipt['status']='uploaded';save()
                proc=live.debug_process(port)
                raw,done,idle=read_guest_lines(proc,args.timeout)
                (out/'guest_usb.raw').write_bytes(raw)
                lines=normalize_log(raw)
                (out/'guest_usb.log').write_text(lines)
                receipt['usb_sha256']=sha(out/'guest_usb.raw')
                if not done or not idle:raise RuntimeError('missing DONE or AUX_IDLE; raw capture retained')
                strict=verify(lines,exp,pred)
                (out/'strict.json').write_text(json.dumps(strict,indent=2,sort_keys=True)+'\n')
                receipt['status']='completed';receipt['physical_measurement_taken']=True;save()
            finally:
                if proc:live.terminate_child(proc)
        print('STRICT PASS',out,'ROM',ROM_SHA,flush=True)
    except BaseException as exc:
        receipt['status']='failed';receipt['error']=f'{type(exc).__name__}: {exc}';save()
        (out/'strict_failure.json').write_text(json.dumps({'passed':False,'error':str(exc)},indent=2)+'\n')
        raise
    finally:
        receipt['end_utc']=dt.datetime.now(dt.timezone.utc).isoformat();save()

if __name__=='__main__':main()
