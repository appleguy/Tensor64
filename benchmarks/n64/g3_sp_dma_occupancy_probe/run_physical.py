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
geometry=os.environ.get('G3_DMA_GEOMETRY') in ('1','2'); geometry2=os.environ.get('G3_DMA_GEOMETRY')=='2'
rom=pathlib.Path(os.environ.get('G3_DMA_ROM',root/'benchmarks/n64/g3_sp_dma_occupancy_probe'/('g3_sp_dma_geometry2_probe.z64' if geometry2 else 'g3_sp_dma_geometry_probe.z64' if geometry else 'g3_sp_dma_occupancy_probe.z64')))
out=pathlib.Path('/Volumes/NVM/Tensor64-Private/working/g3_sp_dma_occupancy_probe')/('t64-probe-console-price-tick-sp-geometry2' if geometry2 else 't64-probe-console-20261111-sp-geometry' if geometry else 't64-probe-console-20261111-sp-occupancy')
out.mkdir(parents=True,exist_ok=True)
run=int(sys.argv[1]); log=out/f'guest-{run}.log'
if log.exists(): raise SystemExit('capture exists')
if pathlib.Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/CONSOLE-BUSY').exists(): raise SystemExit('console reserved')
live.guard()
with sc64_session('PI group probe',wait_timeout=3600,hold_timeout=300,preflight_ping=True,teardown_reboot=True), reserve_console():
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
     if 'T64OCC,DONE,ok=0' in line or 'T64BENCH,CRASH,' in line: raise RuntimeError(line)
     if 'T64OCC,DONE,ok=1' in line: done=True
 finally: live.terminate_child(p)
 if not done: raise RuntimeError('missing DONE')
lines=log.read_text().splitlines(); samples=[x for x in lines if x.startswith('T64OCC,SAMPLE,')]
nums=[x for x in lines if x.startswith('T64OCC,NUM,')]
if len(samples)!=(48 if geometry2 else 80 if geometry else 48) or len(nums)!=(0 if geometry else 32) or any('errors=0' not in x for x in samples+nums): raise RuntimeError('invalid samples')
print('physical run',run,'samples',len(samples),'ok')
