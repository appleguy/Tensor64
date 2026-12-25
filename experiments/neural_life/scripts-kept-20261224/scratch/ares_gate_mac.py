from pathlib import Path
import subprocess, shutil, time, json, re, hashlib, sys
rom = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
root.mkdir(parents=True, exist_ok=True)
shutil.copy2(rom, root / rom.name)
args = ['/Applications/ares.app/Contents/MacOS/ares', '--system', 'Nintendo 64', '--no-file-prompt',
        '--setting', 'Audio/Driver=None', '--setting', 'Video/Driver=Metal',
        '--setting', 'Video/Blocking=false', '--setting', 'Video/ThreadedRenderer=true',
        '--setting', 'Nintendo64/ExpansionPak=true', rom.name]
t0 = time.monotonic()
with (root / 'ares.log').open('w') as log:
    p = subprocess.Popen(args, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    deadline = t0 + 120
    while p.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
        s = (root / 'ares.log').read_text(errors='replace')
        checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', s)
        tex = re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)', s)
        v20 = re.findall(r'LIFE,V20_CHECK,gen=(\d+),tiles=(\d+),cells=(\d+),errors=(\d+)', s)
        if checks and int(checks[-1][0]) >= 63 and len(v20) >= 2 and tex and int(tex[-1][0]) >= 192:
            time.sleep(1.0)
            break
    alive = p.poll() is None
    if alive:
        p.terminate()
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=5)
s = (root / 'ares.log').read_text(errors='replace')
rec = {'variant': 'group4_v31_checked_fusedir_palext', 'rom': rom.name,
       'sha256': hashlib.sha256(rom.read_bytes()).hexdigest(),
       'alive_at_stop': alive,
       'neural_check': re.findall(r'LIFE,RSP_NEURAL_CHECK[^\n]+', s),
       'texture_check': re.findall(r'LIFE,TEXTURE_ORACLE[^\n]+', s),
       'v20_check': re.findall(r'LIFE,V20_CHECK[^\n]+', s),
       'snapshot_check': re.findall(r'LIFE,SNAPSHOT_CHECK[^\n]+', s),
       'frames': re.findall(r'LIFE,CPU_ART_FRAME[^\n]+', s)[-1:],
       'errors': re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|LIFE,V20_SCATTER_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE|LIFE,RSP_NEURAL_FAIL)[^\n]+', s),
       'bad_cache': s.count('CACHE access to non-cacheable')}
checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', s)
rec['verified_generations'] = int(checks[-1][0]) + 1 if checks else 0
rec['int32_errors'] = int(checks[-1][3]) if checks else -1
gates = re.findall(r'quant_errors=(\d+),float_errors=(\d+)', s)
rec['quant_errors'] = int(gates[-1][0]) if gates else -1
rec['float_errors'] = int(gates[-1][1]) if gates else -1
tex = re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)', s)
rec['texture_pixels_checked'] = int(tex[-1][1]) if tex else 0
rec['texture_errors'] = int(tex[-1][2]) if tex else -1
rec['all_rsp_ok'] = bool(checks) and all(int(c[1]) == 1 for c in checks)
v20ok = bool(v20) and all(int(x[3]) == 0 and int(x[1]) == 240 and int(x[2]) == 122880 for x in v20)
rec['v20_scatter_ok'] = v20ok
snaps = re.findall(r'LIFE,SNAPSHOT_CHECK,step=(\d+),checked=(\d+),errors=(\d+)', s)
rec['snapshot_checked'] = int(snaps[-1][1]) if snaps else 0
rec['snapshot_errors'] = int(snaps[-1][2]) if snaps else 0
rec['elapsed_s'] = round(time.monotonic() - t0, 1)
rec['pass'] = (rec['verified_generations'] >= 64 and rec['int32_errors'] == 0 and rec['quant_errors'] == 0
               and rec['float_errors'] == 0 and rec['texture_pixels_checked'] >= 64 * 512 * 24
               and rec['texture_errors'] == 0 and rec['all_rsp_ok'] and v20ok
               and rec['snapshot_errors'] == 0
               and not rec['errors'] and not rec['bad_cache'])
(root / 'result.json').write_text(json.dumps(rec, indent=2) + '\n')
print(json.dumps({k: rec[k] for k in ('variant', 'sha256', 'verified_generations', 'int32_errors',
      'quant_errors', 'float_errors', 'texture_pixels_checked', 'texture_errors', 'all_rsp_ok',
      'v20_check', 'errors', 'bad_cache', 'elapsed_s', 'pass')}, indent=1))
if not rec['pass']:
    raise SystemExit(1)
