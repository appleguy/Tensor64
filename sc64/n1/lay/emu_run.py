#!/usr/bin/env python3
"""emu_run.py ROM OUTDIR [--rsp] [--cpu]: run in the profiler ares until DONE, guest log in OUTDIR/guest.log"""
import os, pty, subprocess, sys, threading, time
from pathlib import Path
rom, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(exist_ok=True)
A = Path(os.environ.get('ARES', Path.home()/'T64-build/ares-rebase-20261217/ares-build/desktop-ui/ares.app/Contents/MacOS/ares'))
env = dict(os.environ)
if '--rsp' in sys.argv: env['T64_RSP_PROFILE'] = str(out/'rsp')
if '--cpu' in sys.argv: env['T64_CPU_PROFILE'] = str(out/'cpu.tsv')
m, s = pty.openpty(); log = out/'guest.log'; f = log.open('wb'); t0 = time.time()
p = subprocess.Popen([str(A), '--system', 'Nintendo 64', '--no-file-prompt', '--setting', 'Audio/Driver=None', '--setting', 'Video/Blocking=false', '--setting', 'Input/Defocus=Block', '--setting', 'Nintendo64/ExpansionPak=true', str(rom)], cwd=out, stdout=s, stderr=s, stdin=subprocess.DEVNULL, env=env)
os.close(s)
def pump():
    while True:
        try: b = os.read(m, 65536)
        except OSError: return
        if not b: return
        f.write(b.replace(b'\r\n', b'\n')); f.flush()
threading.Thread(target=pump, daemon=True).start()
lim = float(os.environ.get('LIMIT', 400))
while time.time()-t0 < lim and p.poll() is None:
    time.sleep(.3)
    b = log.read_bytes()
    if b'DONE' in b[-400:]: break
    if b'CPU EXCEPTION' in b or b'ASSERTION FAILED' in b: time.sleep(1); print('crashed'); break
time.sleep(.5); p.terminate()
try: p.wait(5)
except subprocess.TimeoutExpired: p.kill()
print('emulator %.0f s' % (time.time()-t0))
