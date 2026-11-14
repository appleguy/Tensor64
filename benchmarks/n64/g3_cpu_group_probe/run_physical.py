import contextlib, hashlib, os, pathlib, select, sys, time
root=pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'scripts'))
import sc64_live as live
from sc64_lock import sc64_session
busy=pathlib.Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/CONSOLE-BUSY')
@contextlib.contextmanager
def reserve_console():
 fd=os.open(busy,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 try:
  os.write(fd,('t64-probe-console pid='+str(os.getpid())+'\n').encode()); os.close(fd); fd=-1
  yield
 finally:
  if fd>=0: os.close(fd)
  busy.unlink()
rom=pathlib.Path(os.environ.get('G3_CPUG_ROM',root/'benchmarks/n64/g3_cpu_group_probe/g3_cpu_group_probe.z64'))
out=pathlib.Path('/Volumes/NVM/Tensor64-Private/working/g3_cpu_group_probe/t64-probe-console-price-tick-cpu-groups')
out.mkdir(parents=True,exist_ok=True)
run=int(sys.argv[1]); log=out/f'guest-{run}.log'
if log.exists(): raise SystemExit('capture exists')
if pathlib.Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/CONSOLE-BUSY').exists(): raise SystemExit('console reserved')
live.guard()
with sc64_session('CPU group probe',wait_timeout=3600,hold_timeout=300,preflight_ping=True,teardown_reboot=True), reserve_console():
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
     if 'T64CPUG,DONE,ok=0' in line or 'T64BENCH,CRASH,' in line: raise RuntimeError(line)
     if 'T64CPUG,DONE,ok=1' in line: done=True
 finally: live.terminate_child(p)
 if not done: raise RuntimeError('missing DONE')
samples=[x for x in log.read_text().splitlines() if x.startswith('T64CPUG,SAMPLE,')]
if len(samples)!=2*9*8: raise RuntimeError('invalid samples')
print('physical run',run,'samples',len(samples),'ok')
