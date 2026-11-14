import hashlib, os, pathlib, select, struct, sys, time, zlib

root = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / 'scripts'))
import sc64_live as live
from sc64_lock import sc64_session

rom = root / 'benchmarks/n64/g3_remaining_services_probe/g3_remaining_services_probe.z64'
out = pathlib.Path('/Volumes/NVM/Tensor64-Private/working/g3_remaining_services_probe/t64-tick-calib-20261113-v2')
out.mkdir(parents=True, exist_ok=True)
run = int(sys.argv[1])
log = out / f'guest-{run}.log'
if log.exists():
    raise SystemExit('capture exists')
if pathlib.Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/CONSOLE-BUSY').exists():
    raise SystemExit('console reserved')

live.guard()
with sc64_session('g3 remaining services probe', wait_timeout=3600, hold_timeout=300, preflight_ping=True, teardown_reboot=True):
    port = live.choose_port()
    cp = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram', '--no-shadow', str(rom)], timeout=180)
    if cp.returncode:
        raise RuntimeError('upload failed ' + cp.stderr)
    p = live.debug_process(port)
    done = False
    pending = ''
    try:
        with log.open('w') as f:
            f.write('ROM_SHA256=' + hashlib.sha256(rom.read_bytes()).hexdigest() + '\n')
            end = time.monotonic() + 120
            while time.monotonic() < end and not done:
                ready, _, _ = select.select([p.stdout.fileno()], [], [], 0.25)
                if not ready:
                    if p.poll() is not None:
                        break
                    continue
                chunk = os.read(p.stdout.fileno(), 65536)
                if not chunk:
                    break
                s = chunk.decode('utf-8', errors='replace')
                f.write(s)
                f.flush()
                pending += s
                while '\n' in pending:
                    line, pending = pending.split('\n', 1)
                    if 'T64REM,DONE,ok=0' in line or 'T64BENCH,CRASH,' in line:
                        raise RuntimeError(line)
                    if 'T64REM,DONE,ok=1' in line:
                        done = True
    finally:
        live.terminate_child(p)
    if not done:
        raise RuntimeError('missing DONE')

rom_bytes = rom.read_bytes()
lines = log.read_text().splitlines()
samples = [x for x in lines if x.startswith('T64REM,SAMPLE,')]
# 2*4*8 (step_embed) + 2*4*8 (input_pi) + 2*8 (input_decode) + 2*4*8 (rope) = 208
if len(samples) != 208 or any('ok=1' not in x for x in samples):
    raise RuntimeError(f'invalid samples count={len(samples)}')

ref = {}
for l in (pathlib.Path(__file__).parent / 'host_ref.txt').read_text().split():
    k = dict(p.split('=') for p in l.split(','))
    ref[(k['op'], k['pat'], k['n'])] = k['crc']

def host_input_decode_crc(row: bytes) -> str:
    vals = []
    for c in range(512):
        b = row[c // 2]
        code = ((b >> (4 * (c & 1))) & 15) - 8
        g = c // 64
        scale = (row[256 + g * 2] << 8) | row[256 + g * 2 + 1]
        vals.append(float(code) * (float(scale) / 32768.0))
    return f'{zlib.crc32(struct.pack(">512f", *vals)) & 0xffffffff:08x}'

for x in samples:
    k = dict(p.split('=') for p in x.split(',')[2:])
    op, pat, n = k['op'], k['pat'], k['n']
    if op in ('step_embed', 'rope'):
        if ref[(op, pat, n)] != k['crc']:
            raise RuntimeError('exact-output mismatch ' + x)
    elif op == 'input_pi':
        off = 0x1000 + int(pat) * 4096
        expected = f'{zlib.crc32(rom_bytes[off:off + int(n)]) & 0xffffffff:08x}'
        if expected != k['crc']:
            raise RuntimeError(f'pi crc mismatch expected={expected} got={x}')
    elif op == 'input_decode':
        off = 0x1000 + int(pat) * 4096
        expected = host_input_decode_crc(rom_bytes[off:off + 272])
        if expected != k['crc']:
            raise RuntimeError(f'decode crc mismatch expected={expected} got={x}')

print('physical run', run, 'samples', len(samples), 'exact ok', log)
