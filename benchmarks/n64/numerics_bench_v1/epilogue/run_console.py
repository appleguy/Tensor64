"""One serialized, digest-pinned epilogue batch; preserve failed attempts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time
from verify import verify
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts'))
import sc64_live
from sc64_lock import sc64_session, reserve_console, release_reservation, live_reservations, _park_digest

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--rom',type=Path,required=True); p.add_argument('--sha',required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if a.out.resolve().is_relative_to(ROOT) or sha(a.rom)!=a.sha: p.error('output location or ROM hash')
    a.out.mkdir(parents=True,exist_ok=False)
    rec={'rom_sha256':a.sha,'status':'started','rom_readback':'not performed','clock_calibration':'unknown','hardware_identity':'not independently recorded'}
    who='t64-hw-ops-epilogue'; reserved=False
    try:
        sc64_live.guard(); rec['pin']=sc64_live.pin_record(); rec['deployer_sha256']=sha(sc64_live.DEPLOYER)
        rec['park_sha256']=_park_digest()
        if not rec['park_sha256']: raise RuntimeError('digest-pinned idle ROM unavailable')
        if any(x.get('who')==who for x in live_reservations()): raise RuntimeError('reservation already held')
        reserve_console(who,10); reserved=True; os.environ['T64_SC64_RESERVATION_NAME']=who
        with (a.out/'raw.log').open('xb') as raw:
            with sc64_session(who,wait_timeout=3600,hold_timeout=120,preflight_ping=True,teardown_reboot=True):
                port=sc64_live.choose_port(); rec['port']=port
                cp=sc64_live.deployer_cmd(port,['upload','--reboot','--save-type','sram','--no-shadow',str(a.rom)],timeout=30)
                (a.out/'upload.log').write_text(cp.stdout+cp.stderr)
                if cp.returncode: raise RuntimeError('upload failed')
                child=sc64_live.debug_process_bytes(port)
                try:
                    end=time.monotonic()+70; buf=b''; done=False
                    while time.monotonic()<end:
                        ready,_,_=select.select([child.stdout],[],[],.5)
                        if ready:
                            b=os.read(child.stdout.fileno(),65536)
                            if not b: break
                            raw.write(b); raw.flush(); buf+=b
                            if len(buf)>1000000: raise RuntimeError('oversize capture')
                            if b'T64EPI,DONE,' in buf and b'\n' in buf.split(b'T64EPI,DONE,',1)[1]: done=True; break
                        elif child.poll() is not None: break
                    if not done: raise RuntimeError('incomplete capture')
                finally: sc64_live.terminate_child(child)
        if sha(a.rom)!=a.sha: raise RuntimeError('ROM changed')
        (a.out/'verified.json').write_text(json.dumps(verify((a.out/'raw.log').read_bytes()),indent=2)+'\n')
        rec['status']='transcript_verified'
    except Exception as e:
        rec['status']='failed'; rec['error']=repr(e); raise
    finally:
        if reserved: release_reservation(who)
        os.environ.pop('T64_SC64_RESERVATION_NAME',None)
        (a.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__': main()
