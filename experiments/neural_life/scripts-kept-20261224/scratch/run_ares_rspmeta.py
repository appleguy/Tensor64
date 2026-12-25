from pathlib import Path
import subprocess, shutil, time, json, re, hashlib
rom = Path('/Volumes/NVM/t64-life-stg-20261218/experiments/neural_life/neural_life_v29_480i_group4_v31_checked_texcached_texfast_paintfast_packfast_scfast_macrofast_teachfast_nobi_dscatter_rspmeta_packcde_ewb_sched_checked.z64')
out = Path('/tmp/ares-v31-rspmeta'); out.mkdir(parents=True, exist_ok=True)
shutil.copy2(rom, out / rom.name)
args = ['/Applications/ares.app/Contents/MacOS/ares', '--system', 'Nintendo 64', '--no-file-prompt',
        '--setting', 'Audio/Driver=None', '--setting', 'Video/Driver=Metal', '--setting', 'Video/Blocking=false',
        '--setting', 'Video/ThreadedRenderer=true', '--setting', 'Nintendo64/ExpansionPak=true', rom.name]
t0 = time.monotonic()
with (out / 'ares.log').open('w') as log:
    p = subprocess.Popen(args, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    deadline = t0 + 200
    while p.poll() is None and time.monotonic() < deadline:
        time.sleep(.5)
        s = (out / 'ares.log').read_text(errors='replace')
        checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', s)
        v20 = re.findall(r'LIFE,V20_CHECK,gen=(\d+),tiles=(\d+),cells=(\d+),errors=(\d+)', s)
        if checks and int(checks[-1][0]) >= 63 and len(v20) >= 2:
            break
    alive = p.poll() is None
    if alive:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(timeout=5)
s = (out / 'ares.log').read_text(errors='replace')
rec = {'variant': 'group4_v31_checked_rspmeta_sched', 'sha256': hashlib.sha256(rom.read_bytes()).hexdigest(),
       'alive_at_stop': alive,
       'neural_check': re.findall(r'LIFE,RSP_NEURAL_CHECK[^\n]+', s),
       'texture_check': re.findall(r'LIFE,TEXTURE_ORACLE[^\n]+', s),
       'v20_check': re.findall(r'LIFE,V20_CHECK[^\n]+', s),
       'frames': re.findall(r'LIFE,CPU_ART_FRAME[^\n]+', s)[-1:],
       'errors': re.findall(r'(?:LIFE,V20_NUMERIC_FAIL|T64BENCH,CRASH|LIFE,V20_RSP_FAILURE|LIFE,V20_SCATTER_FAIL)[^\n]+', s),
       'bad_cache': s.count('CACHE access to non-cacheable')}
checks = re.findall(r'LIFE,RSP_NEURAL_CHECK,step=(\d+),ok=(\d+),checked=(\d+),errors=(\d+)', s)
rec['verified_generations'] = int(checks[-1][0]) + 1 if checks else 0
rec['all_rsp_ok'] = bool(checks) and all(int(c[1]) == 1 for c in checks)
v20ok = len(re.findall(r'LIFE,V20_CHECK,gen=\d+,tiles=240,cells=122880,errors=0', s)) >= 2
tex = re.findall(r'LIFE,TEXTURE_ORACLE,frame=(\d+),checked=(\d+),errors=(\d+)', s)
rec['v20_scatter_ok'] = v20ok
rec['texture_pixels_checked'] = int(tex[-1][1]) if tex else 0
rec['texture_errors'] = int(tex[-1][2]) if tex else -1
rec['elapsed_s'] = round(time.monotonic() - t0, 1)
rec['pass'] = (rec['verified_generations'] >= 64 and rec['all_rsp_ok'] and v20ok and
               rec['texture_errors'] == 0 and not rec['errors'] and not rec['bad_cache'])
(out / 'result.json').write_text(json.dumps(rec, indent=2) + '\n')
print(json.dumps({k: rec[k] for k in ('variant', 'sha256', 'verified_generations', 'all_rsp_ok',
      'v20_scatter_ok', 'v20_check', 'texture_check', 'errors', 'bad_cache', 'elapsed_s', 'pass')}, indent=1))
