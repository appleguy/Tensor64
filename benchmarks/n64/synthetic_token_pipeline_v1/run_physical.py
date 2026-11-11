#!/usr/bin/env python3
"""Bounded SC64 acquisition composed from the maintained session/capture tools."""
from pathlib import Path
import argparse,hashlib,json,os,select,subprocess,sys,time,uuid
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(HERE))
import sc64_live as live
from sc64_lock import require_rom_status
from run_rdram_probe_physical import RawCapture,_recorded_rowpair_session,_q6_dump
from verify import validate_build,verify,parse_text
PRIVATE=Path('/Volumes/NVM/Tensor64-Private/working/physical-sc64/synthetic-token').resolve()
PARK=Path('/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--build',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--offline-preflight',action='store_true');ap.add_argument('--wait-lock',type=float,default=300);args=ap.parse_args()
    build=args.build.resolve();out=args.output.resolve();manifest=validate_build(build)
    if not out.is_relative_to(PRIVATE) or out==PRIVATE or out.exists():raise SystemExit('capture must be new, private and create-only')
    pin=PARK.with_name('current.sha256').read_text().split()[0]
    if sha(PARK)!=pin:raise SystemExit('park ROM pin mismatch')
    if args.offline_preflight:
        print('OFFLINE PREFLIGHT PASS; exact source/ROM/host-reference/shape/park pins; NO SC64 ACCESS');return
    require_rom_status(build/'synthetic_token.z64')
    live.guard();out.mkdir(parents=True,exist_ok=False)
    meta={'schema':'tensor64-synthetic-token-run-v1','domain':'PHYS','data_status':'UNCLEAN','runner_session_id':str(uuid.uuid4()),'started_at_utc':utc(),'status':'starting','rom_sha256':manifest['rom_sha256'],'manifest_sha256':sha(build/'manifest.json'),'runner_sha256':sha(Path(__file__).resolve()),'park_sha256':pin,'source_commit':manifest['source_commit'],'physical_upload_performed':False,'coherent_lm_generation':False}
    def save():
        (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
        (out/'run_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    save();error=None;proc=None;raw=None
    try:
        with _recorded_rowpair_session('SCO-80 synthetic F2/F3 token resource envelope',wait_timeout=args.wait_lock,hold_timeout=1200,output_path=out,meta=meta,park_readback_path=out/'park_rom_readback.z64'):
            try:
                port=live.choose_port();meta['port']=port
                if 'SC64A9NQ69' not in port:raise RuntimeError('wrong SC64 identity')
                cp=subprocess.run([str(live.DEPLOYER),'-p',port,'upload','--reboot','--save-type','sram','--no-shadow',str(build/'synthetic_token.z64')],cwd=ROOT,stdin=subprocess.PIPE,text=True,capture_output=True,timeout=120,check=False)
                (out/'upload.log').write_text(cp.stdout+cp.stderr)
                if cp.returncode:raise RuntimeError('upload failed')
                meta['physical_upload_performed']=True;meta['status']='capturing';save()
                raw=RawCapture(out/'usb_raw.bin',meta['runner_session_id']);proc=live.debug_process_bytes(port)
                payload=bytearray();pending=bytearray();deadline=time.monotonic()+900;start_deadline=time.monotonic()+35;start_seen=False;done=False
                while time.monotonic()<deadline and not done:
                    if not start_seen and time.monotonic()>start_deadline:raise TimeoutError('guest START missing; no repeat')
                    ready,_,_=select.select([proc.stdout],[],[],1)
                    if not ready:
                        if proc.poll() is not None:raise RuntimeError('listener exited before completion')
                        continue
                    chunk=os.read(proc.stdout.fileno(),65536)
                    if not chunk:raise RuntimeError('listener closed before completion')
                    raw.write(chunk);payload.extend(chunk);pending.extend(chunk)
                    while b'\n' in pending:
                        line,_,rest=pending.partition(b'\n');pending=bytearray(rest);text=line.decode('utf8',errors='replace');print(text,flush=True)
                        if text.startswith('T64STP,START,'):start_seen=True
                        if 'CRASH' in text or text.startswith('T64STP,ERROR'):raise RuntimeError('guest error; preserve capture and restore')
                        if text.startswith('T64STP,DONE,'):done=True
                if not done:raise TimeoutError('bounded capture timeout')
                live.terminate_child(proc);proc=None;raw.close();meta.update(raw.receipt_fields());raw=None
                (out/'guest.txt').write_bytes(payload)
                parse_text(payload.decode('utf8'),manifest)
                rb=_q6_dump(port,0,manifest['rom_bytes'],out/'rom_readback.bin',out/'rom_readback.log')
                if rb['returncode']:raise RuntimeError('ROM readback failed')
                rom=(build/'synthetic_token.z64').read_bytes();back=(out/'rom_readback.bin').read_bytes();lo,hi=manifest['capture_mutable_interval']
                if len(back)!=len(rom) or back[:lo]!=rom[:lo] or back[hi:]!=rom[hi:]:raise RuntimeError('ROM differs outside registered 512-byte mailbox')
                meta['rom_readback_sha256']=sha(out/'rom_readback.bin');meta['status']='payload_passed'
            finally:
                live.terminate_child(proc)
                if raw:raw.close();meta.update(raw.receipt_fields())
                save()
    except Exception as exc:
        error=type(exc).__name__+': '+str(exc);meta['status']='failed';meta['error']=error
    meta['finished_at_utc']=utc();save()
    if not error:
        try:
            result=verify(build,out);(out/'strict.json').write_text(json.dumps(result,indent=2)+'\n');meta['status']='verified';meta['strict_passed']=True;save();print(json.dumps(result['summaries'],indent=2))
        except Exception as exc:
            error=type(exc).__name__+': '+str(exc);meta['status']='failed';meta['error']=error;save()
    if error:raise SystemExit(error)
if __name__=='__main__':main()
