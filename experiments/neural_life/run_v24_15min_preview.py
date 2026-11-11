#!/usr/bin/env python3
"""Owner-authorized V24 256p hardware 15-minute controller-preview session.
SC64 lease must be explicitly available before --run. SHA-pinned upload,
bounded two-stage raw USB collection, no canonical repo source writes.
"""
import argparse,datetime as dt,hashlib,json,queue,re,subprocess,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CANON=Path('/Volumes/NVM/AI Coding Projects/Tensor64')
sys.path.insert(0,str(CANON/'scripts'))
from sc64_lock import sc64_session,park_console,release_reservation
import sc64_live as live

ROMS={
 'checked':('neural_life_v24_safe_256p_checked.z64',
  'bdda472c05d0972b0b3936aafd4e985bbba1a83af70aed153c61ae1fb6093f43'),
 'art':('neural_life_v24_safe_256p_art.z64',
  'a5faaeca101518743f7e95a2fe89866f058e57649c79baed33d4b54bc7192034')
}
CAPTURE=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v24-preview-15min-physical-20261023')

def reader(proc,events):
    for line in proc.stdout:
        events.put(line)
    events.put(None)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def capture(port,out,seconds):
    proc=live.debug_process(port)
    events=queue.Queue()
    threading.Thread(target=reader,args=(proc,events),daemon=True).start()
    try:
        end=time.monotonic()+seconds
        with (out/'usb_log.txt').open('w') as log:
            while time.monotonic()<end:
                try:line=events.get(timeout=min(1.0,max(0.001,end-time.monotonic())))
                except queue.Empty:continue
                if line is None:break
                log.write(dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')+
                          ' '+line)
                log.flush()
                if any(tag in line for tag in ('LIFE,V20_CHECK','LIFE,CPU_ART_FRAME',
                            'LIFE,V20_NUMERIC_FAIL','T64BENCH,CRASH',
                            'LIFE,V20_RSP_FAILURE')):
                    print(line.rstrip(),flush=True)
                if ('LIFE,V20_NUMERIC_FAIL' in line or 'T64BENCH,CRASH' in line
                    or 'LIFE,V20_RSP_FAILURE' in line):
                    break
    finally:
        live.terminate_child(proc)
    text=(out/'usb_log.txt').read_text(errors='replace')
    frames=[int(x) for x in re.findall(r'LIFE,CPU_ART_FRAME,frames=(\d+)',text)]
    checks=re.findall(r'LIFE,V20_CHECK[^\n]+',text)
    errors=re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+',text)
    return {'frames':frames,'checks':checks,'errors':errors,'usb_sha256':sha(out/'usb_log.txt')}

def run():
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    args=p.parse_args()
    for name,(file,want) in ROMS.items():
        rom=ROOT/file
        if not rom.exists() or sha(rom)!=want:
            raise SystemExit(f'Missing/wrong ROM: {file}')
    if not args.run:
        print(json.dumps({'state':'dry-run','roms':ROMS,'capture':str(CAPTURE)},indent=2))
        return
    if CAPTURE.exists():raise SystemExit('Capture already exists, never overwrite')
    live.guard()
    CAPTURE.mkdir(parents=True)
    metadata={'state':'starting','roms':ROMS,'start_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        with sc64_session('Neural Life V24 progressive 15min controller TV preview',
                          wait_timeout=1.0,hold_timeout=1120,
                          preflight_ping=True,teardown_reboot=True) as session:
            try:
                metadata['identity']=session.identify()
                port=live.choose_port()
                for name,seconds in (('checked',40),('art',900)):
                    file,want=ROMS[name]
                    out=CAPTURE/name
                    out.mkdir()
                    result=live.deployer_cmd(port,['upload','--reboot','--save-type','sram',
                                      '--no-shadow',str(ROOT/file)],timeout=120)
                    (out/'upload.log').write_text(result.stdout+result.stderr)
                    if result.returncode:raise RuntimeError(f'Upload {name} failed')
                    data=capture(port,out,seconds)
                    (out/'result.json').write_text(json.dumps(data,indent=2)+'\n')
                    if data['errors']:raise RuntimeError(f'Guest failure in {name}: {data["errors"]}')
                    if name=='checked' and len(data['checks'])<2:
                        raise RuntimeError('Checked stage did not verify two full generations')
                    if name=='art' and len(data['frames'])<3:
                        raise RuntimeError('Art did not log three progressive frame markers')
                    print('STAGE PASS',name,'checks',len(data['checks']),
                          'frames',data['frames'][-3:],flush=True)
                metadata['state']='preview_complete_park_on_teardown'
                metadata['end_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
                print('VISUAL_PREVIEW_15MIN_COMPLETE_SHA256='+ROMS['art'][1],flush=True)
            except BaseException:
                park_console(port=session.port)
                metadata['state']='failed_parked'
                raise
    finally:
        metadata['end_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        (CAPTURE/'meta.json').write_text(json.dumps(metadata,indent=2)+'\n')
        release_reservation('neural-life')
if __name__=='__main__':
    run()
