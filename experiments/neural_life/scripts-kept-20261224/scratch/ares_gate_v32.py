"""Ares functional gate for V32 checked ROM (never timing evidence)."""
from pathlib import Path
import subprocess, shutil, time, json, re, hashlib, sys

rom = Path(sys.argv[1])
root = Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
name = 'group4_v31_checked_v32'
out = root / name
out.mkdir(exist_ok=True)
shutil.copy2(rom, out / rom.name)
args = ['/Applications/ares.app/Contents/MacOS/ares', '--system', 'Nintendo 64', '--no-file-prompt',
        '--setting', 'Audio/Driver=None', '--setting', 'Video/Driver=Metal',
        '--setting', 'Video/Blocking=false', '--setting', 'Video/ThreadedRenderer=true',
        '--setting', 'Nintendo64/ExpansionPak=true', rom.name]
with (out / 'ares.log').open('w') as log:
    proc = subprocess.Popen(args, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 240
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
        progress = (out / 'ares.log').read_text(errors='replace')
        checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', progress)
        tex = re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)', progress)
        if checks and int(checks[-1][0]) >= 63 and tex and int(tex[-1][0]) >= 96:
            time.sleep(1.5)
            break
    alive = proc.poll() is None
    if alive:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=5)
s = (out / 'ares.log').read_text(errors='replace')
rec = {
    'variant': name,
    'rom': rom.name,
    'sha256': hashlib.sha256(rom.read_bytes()).hexdigest(),
    'alive_at_stop': alive,
    'neural_check': re.findall(r'LIFE,RSP_NEURAL_CHECK[^\n]+', s),
    'texture_check': re.findall(r'LIFE,TEXTURE_ORACLE[^\n]+', s),
    'v20_check': re.findall(r'LIFE,V20_CHECK[^\n]+', s),
    'frames': re.findall(r'LIFE,CPU_ART_FRAME[^\n]+', s)[-1:],
    'errors': re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|LIFE,V20_SCATTER_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE)[^\n]+', s),
    'bad_cache': s.count('CACHE access to non-cacheable'),
}
checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', s)
rec['verified_generations'] = int(checks[-1][0]) + 1 if checks else 0
rec['verified_int32_sums'] = int(checks[-1][2]) if checks else 0
rec['int32_errors'] = int(checks[-1][3]) if checks else -1
gates = re.findall(r'quant_errors=(\d+),float_errors=(\d+)', s)
rec['quant_errors'] = int(gates[-1][0]) if gates else -1
rec['float_errors'] = int(gates[-1][1]) if gates else -1
tex = re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)', s)
rec['texture_pixels_checked'] = int(tex[-1][1]) if tex else 0
rec['texture_errors'] = int(tex[-1][2]) if tex else -1
rec['all_rsp_ok'] = bool(checks) and all(int(c[1]) == 1 for c in checks)
rec['v20_scatter_ok'] = not any('V20_SCATTER_FAIL' in l for l in rec['errors']) and 'LIFE,V20_CHECK' in s
rec['pass'] = (rec['verified_generations'] >= 64
               and rec['int32_errors'] == 0 and rec['quant_errors'] == 0 and rec['float_errors'] == 0
               and rec['texture_pixels_checked'] >= 64 * 512 * 24 and rec['texture_errors'] == 0
               and rec['all_rsp_ok'] and rec['v20_scatter_ok'] and not rec['errors'] and not rec['bad_cache'])
(out / 'result.json').write_text(json.dumps(rec, indent=2) + '\n')
print(json.dumps(rec))
if not rec['pass']:
    raise SystemExit(f'ARES FAIL {name}: {out}/result.json')
