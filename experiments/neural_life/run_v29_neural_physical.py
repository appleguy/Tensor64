"""Bounded, hash-pinned matched V25 ABBA console experiment. Always park."""
from pathlib import Path
import datetime as dt,hashlib,json,queue,re,subprocess,sys,threading,time,statistics
ROOT=Path(__file__).resolve().parent
CANON=Path('/Volumes/NVM/AI Coding Projects/Tensor64')
sys.path.insert(0,str(CANON/'scripts'))
from sc64_lock import sc64_session,release_reservation
import sc64_live as live

SHA={
 'checked':('neural_life_v29_480i_group4_checked.z64','8eccb22010bd1c24b2d15f3f8c7752b17a91625ecf6787c6afa103e25c40909c'),
 'control':('neural_life_v29_480i_control.z64','c8ecdb1df39ebe80c7b7cfa489b2d7734273c7693a409d8ac424020720b6b8f1'),
 'weight':('neural_life_v29_480i_weight_major.z64','44cf2b55ce1c59fdbf9eb8b51a146dfc02803686e63112afcf29cada2edbb90c'),
 'group4':('neural_life_v29_480i_group4.z64','5f69012857347280e7b8bc12ca0db84bc6fc45b710fb9d5da03b881060cecf66')
}
OUT=Path('/Volumes/NVM/Tensor64-Private/working/neural-life-v29-neural-layout-physical-20261024')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def lines_worker(proc,chan):
 for line in proc.stdout:chan.put(line)
 chan.put(None)
def capture(port,folder,duration):
 proc=live.debug_process(port)
 chan=queue.Queue()
 threading.Thread(target=lines_worker,args=(proc,chan),daemon=True).start()
 try:
  stop=time.monotonic()+duration
  with (folder/'usb_log.txt').open('w') as stream:
   while time.monotonic()<stop:
    try:item=chan.get(timeout=min(1,max(.001,stop-time.monotonic())))
    except queue.Empty:continue
    if item is None:break
    stream.write(dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')+' '+item)
    if any(x in item for x in ('LIFE,V20_NUMERIC_FAIL','T64BENCH,CRASH','LIFE,V20_RSP_FAILURE')):
     break
 finally:live.terminate_child(proc)
 s=(folder/'usb_log.txt').read_text(errors='replace')
 profiles=[tuple(map(int,x)) for x in re.findall(
    r'LIFE,PROFILE,frames=\d+,bands=10,macro_ticks_per_frame=(\d+),'
    r'fine_ticks_per_frame=(\d+),texture_ticks_per_frame=(\d+),'
    r'paint_flush_ticks_per_frame=(\d+)',s)]
 frames=[(dt.datetime.fromisoformat(t),int(f)) for t,f in re.findall(
    r'(\S+) LIFE,CPU_ART_FRAME,frames=(\d+)',s)]
 seconds=(frames[-1][0]-frames[0][0]).total_seconds() if len(frames)>1 else 0
 return {'checks':re.findall(r'LIFE,V20_CHECK[^\n]+',s),
 'errors':re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+',s),
 'samples':len(profiles),'cpu_count_median':{k:statistics.median(row[i] for row in profiles)
   for i,k in enumerate(('macro','fine','texture','paint'))} if profiles else {},
 'frame_first':frames[0][1] if frames else None,
 'frame_last':frames[-1][1] if frames else None,
 'wall_s':seconds,'display_iter_per_s':((frames[-1][1]-frames[0][1])/seconds
   if seconds>0 else None),'cpu_split':re.findall(r'LIFE,CPU_SPLIT[^\n]+',s),
 'sha256_log':digest(folder/'usb_log.txt')}
def main():
 for label,(name,want) in SHA.items():
  if not (ROOT/name).exists() or digest(ROOT/name)!=want:
   raise RuntimeError('ROM SHA mismatch: '+name)
 if OUT.exists():raise RuntimeError('Refuse overwrite capture folder')
 live.guard()
 OUT.mkdir(parents=True)
 meta={'state':'running','started':dt.datetime.now(dt.timezone.utc).isoformat(),'roms':SHA}
 try:
  with sc64_session('Neural Life V29 grouped 18x40 INT8 CPU physical ABBA',
        wait_timeout=1.0,hold_timeout=245,preflight_ping=True,teardown_reboot=True) as session:
   meta['identity']=session.identify()
   port=live.choose_port()
   for index,(variant,seconds) in enumerate((
          ('checked',27),('control',20),('group4',20),
          ('weight',20),('group4',20),('control',20))):
    label=f'{index}_{variant}'
    folder=OUT/label
    folder.mkdir()
    rom=ROOT/SHA[variant][0]
    result=live.deployer_cmd(port,['upload','--reboot','--save-type','sram',
                  '--no-shadow',str(rom)],timeout=80)
    (folder/'upload.txt').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Upload failed '+label)
    summary=capture(port,folder,seconds)
    (folder/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('PHYS',label,json.dumps(summary),flush=True)
    if summary['errors']:raise RuntimeError('Guest error in '+label)
    if variant=='checked' and len(summary['checks'])<2:
     raise RuntimeError('Numerical oracle did not pass 2 generations')
    if len(summary['cpu_count_median'])<4 or not summary['display_iter_per_s']:
     raise RuntimeError('Incomplete profile '+label)
   meta['state']='passed_console_parked_on_teardown'
 finally:
  release_reservation('neural-life')
  meta['finished']=dt.datetime.now(dt.timezone.utc).isoformat()
  (OUT/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
