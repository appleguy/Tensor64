import hashlib, os, pathlib, select, sys, time
root=pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'scripts'))
import sc64_live as live
from sc64_lock import sc64_session
rom=root/'benchmarks/n64/g3_softmax_weight_probe/g3_softmax_weight_probe.z64'
out=pathlib.Path('/Volumes/NVM/Tensor64-Private/working/g3_softmax_weight_probe/t64-tick-calib-20261113')
out.mkdir(parents=True,exist_ok=True)
run=int(sys.argv[1]); log=out/f'guest-{run}.log'
if log.exists(): raise SystemExit('capture exists')
if pathlib.Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/CONSOLE-BUSY').exists(): raise SystemExit('console reserved')
live.guard()
with sc64_session('softmax weight probe',wait_timeout=3600,hold_timeout=300,preflight_ping=True,teardown_reboot=True):
 port=live.choose_port(); cp=live.deployer_cmd(port,['upload','--reboot','--save-type','sram','--no-shadow',str(rom)],timeout=180)
 if cp.returncode: raise RuntimeError('upload failed '+cp.stderr)
 p=live.debug_process(port); done=False; pending=''
 try:
  with log.open('w') as f:
   f.write('ROM_SHA256='+hashlib.sha256(rom.read_bytes()).hexdigest()+'\n'); end=time.monotonic()+120
   while time.monotonic()<end and not done:
    ready,_,_=select.select([p.stdout.fileno()],[],[],.25)
    if not ready:
     if p.poll() is not None: break
     continue
    chunk=os.read(p.stdout.fileno(),65536)
    if not chunk: break
    s=chunk.decode('utf-8',errors='replace'); f.write(s); f.flush(); pending+=s
    while '\n' in pending:
     line,pending=pending.split('\n',1)
     if 'T64SW,DONE,ok=0' in line or 'T64BENCH,CRASH,' in line: raise RuntimeError(line)
     if 'T64SW,DONE,ok=1' in line: done=True
 finally: live.terminate_child(p)
 if not done: raise RuntimeError('missing DONE')
lines=log.read_text().splitlines(); samples=[x for x in lines if x.startswith('T64SW,SAMPLE,')]
if len(samples)!=120 or any('ok=1' not in x for x in samples): raise RuntimeError('invalid samples')
ref={}
for l in (pathlib.Path(__file__).parent/'host_ref.txt').read_text().split():
 k=dict(p.split('=') for p in l.split(',')); ref[(k['pat'],k['n'])]=(k['crc'],k['ws'])
for x in samples:
 k=dict(p.split('=') for p in x.split(',')[2:])
 if ref[(k['pat'],k['n'])]!=(k['crc'],k['ws']): raise RuntimeError('exact-output mismatch '+x)
print('physical run',run,'samples',len(samples),'exact ok',log)
