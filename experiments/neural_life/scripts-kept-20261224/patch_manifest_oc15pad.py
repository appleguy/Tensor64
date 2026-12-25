import json
from pathlib import Path

root = Path('/Volumes/sNVM/workspaces/Tensor64')
mp = root / 'reports/life-cpu-rsp-timing-20261218.html.manifest.json'
m = json.loads(mp.read_text())

html = root / 'reports/life-cpu-rsp-timing-20261218.html'
import hashlib
data = html.read_bytes()
m['files'][0] = {
    'name': 'life-cpu-rsp-timing-20261218.html',
    'bytes': len(data),
    'sha256': hashlib.sha256(data).hexdigest(),
}

for s in m['sources']:
    p = s['path']
    if p == 'repo/experiments/neural_life/build/life_solver.json':
        s['description'] = ('solver output with 187-A oc15pad STG trace; fresh 189-A oc15pad per-step macro profile '
                            'proportions scaled to the 187-A physical macro total (apply ~2.52, teacher ~2.31, motes ~1.92, '
                            'gather ~0.66 ms/frame average); 129-A b1 kept as long checked-physical reference')
    elif p == 'repo/experiments/neural_life/life_frame_solver.py':
        s['description'] = ('frame solver source (187-A oc15pad constants, fresh 189-A oc15pad per-step profile proportions '
                            'scaled to the 187-A physical macro total, 187-A oc15pad trace)')
    elif p == 'repo/experiments/neural_life/render_life_timing_report.py':
        s['description'] = ('timing report generator with detailed progress log, recent candidate table including rejected oc4, '
                            'Ares-only oc9, negative oc12/oc13, non-promoted oc15 and promoted oc6/oc7/oc8/oc10/oc11/oc15pad, '
                            'physical progression, nano bottleneck/candidate findings and evidence labels')
    elif p.endswith('169-A-oc11-stg-202612231209/guest_usb.log'):
        s['description'] = s['description'].replace('(current best,', '(previous best,')

base = 'notes/team/inbox/T64-build/i16-sc64-cpuprof/runs-life-20261218/'
new_sources = [
    (base + '174-A-oc12-stg-202612231642/guest_usb.log',
     '174-A oc12 physical STG log (64 frames, 15.869 ms/frame mean; snapshot-CDE candidate, not promoted)'),
    (base + '175-A-oc12-checked-202612231642/guest_usb.log',
     '175-A oc12 checked physical log (deadline-180 cut, no_pebble_done; 79 texture-oracle lines, 83 RSP checks, 82 snapshot lines, 0 errors)'),
    (base + '176-sc64-restore-idle-run210-202612231642/guest_usb.log',
     'idle ROM restored by run_console.sh after 174-A/175-A (status complete, soft_reset, STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '177-A-oc13-stg-202612231707/guest_usb.log',
     '177-A oc13 physical STG log (64 frames, 15.881 ms/frame mean; negative candidate, not promoted)'),
    (base + '178-A-oc13-checked-202612231707/guest_usb.log',
     '178-A oc13 checked physical log (deadline-180 cut, no_pebble_done; 79 texture-oracle lines, 83 RSP checks, 82 snapshot lines, 0 errors)'),
    (base + '179-sc64-restore-idle-run211-202612231707/guest_usb.log',
     'idle ROM restored by run_console.sh after 177-A/178-A (status complete, soft_reset, STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '180-A-oc15-stg-202612232227/guest_usb.log',
     '180-A oc15 physical STG log (64 frames, 15.801 ms/frame mean; int32 interleaved accumulator/direct-lw apply path without layout pad; not promoted)'),
    (base + '181-A-oc15-checked-202612232227/guest_usb.log',
     '181-A oc15 checked physical log (deadline-180 cut, no_pebble_done; 84 RSP_NEURAL_CHECK lines through step 1279 ok=1/errors=0/quant_errors=0/float_errors=0; 80 texture-oracle lines through frame 3840 = 95,750,615 pixels errors=0; 83 snapshot lines through step 1280 = 1,310,720 cells errors=0; V20 gen0/1 errors=0, no failures)'),
    (base + '224-sc64-restore-idle-202612232230/guest_usb.log',
     'idle ROM restored by run_console.sh after 180-A/181-A (status complete, soft_reset, STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '182-A-oc11-recheck-stg-202612232303/guest_usb.log',
     '182-A oc11 recheck physical STG log (64 frames, 15.843539 ms/frame mean; paired with 183-A oc15; macro 7.543, fine 2.757, texture 5.541, paint 0.000)'),
    (base + '183-A-oc15-recheck-stg-202612232303/guest_usb.log',
     '183-A oc15 recheck physical STG log (64 frames, 15.799028 ms/frame mean; paired with 182-A oc11: total -0.044511 ms/frame, 95% CI crosses zero; fine +0.069580 and texture +0.013206 regressions; not promoted)'),
    (base + '226-sc64-restore-idle-202612232304/guest_usb.log',
     'idle ROM restored by run_console.sh after 182-A/183-A (status complete, soft_reset, STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '186-A-oc11-padpair-stg-202612232358/guest_usb.log',
     '186-A oc11 paired STG physical log (64 frames, 15.844789 ms/frame mean; macro 7.544242, fine 2.757460, texture 5.543054, paint 0.000033; paired with 187-A oc15pad)'),
    (base + '187-A-oc15pad-padpair-stg-202612232358/guest_usb.log',
     '187-A oc15pad physical STG log (current best, 64 frames, 15.723735 ms/frame mean; macro 7.415756, fine 2.757538, texture 5.550198, paint 0.000243; paired vs 186-A oc11 total -0.121054 ms/frame, se 0.023097, 95% CI [-0.167249,-0.074860], 37/64; macro -0.128486, fine +0.000078, texture +0.007144; 512 B post-apply .text pad restores oc11 helper layout)'),
    (base + '229-sc64-restore-idle-202612232358/guest_usb.log',
     'idle ROM restored by run_console.sh after 186-A/187-A (status complete, soft_reset, STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '188-A-oc15pad-checked-202612240004/guest_usb.log',
     '188-A oc15pad checked physical log (current best checked twin, deadline-180 cut, no_pebble_done; 84 RSP_NEURAL_CHECK lines through step 1279 ok=1 checked=0 errors=0 quant_errors=0 float_errors=0; 80 TEXTURE_ORACLE lines through frame 3840 checked=95,750,615 errors=0; 83 SNAPSHOT_CHECK lines through step 1280 checked=1,310,720 errors=0; V20 gen0/1 tiles=240 cells=122880 errors=0; no failures)'),
    (base + '230-sc64-restore-idle-202612240004/guest_usb.log',
     'idle ROM restored by run_console.sh after 188-A (STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + '189-A-oc15padprof-202612240013/guest_usb.log',
     '189-A oc15pad instrumented CPU_PROFILE/RSP_NEURAL_PIPE profile (non-STG profiled twin SHA b86fce7e..., 45 s deadline cut; 58 CPU_SPLIT / 57 RSP_NEURAL_PIPE blocks of 16 steps used for per-step macro proportions scaled to the 187-A physical macro total; twin macro_ticks_per_frame mean 340,340 vs 187-A physical 347,614)'),
    (base + '231-sc64-restore-idle-202612240013/guest_usb.log',
     'idle ROM restored by run_console.sh after 189-A profile (STATUS,heldout_x5_v6,passed, SAVE_DMA_COMPLETE,DONE; idle ROM SHA 8d6d74d3...)'),
    (base + 'ares-v31-oc15/checked/result.json',
     'Ares functional gate result for checked oc15 ROM (pass=true; 64 generations, texture_pixels_checked=4,903,580 incl. +2,359,296 odd-row comparisons, snapshot 65,536 cells, zero RSP/V20/quant/float/int32/texture errors, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0)'),
    (base + 'ares-v31-oc15/stg/result.json',
     'Ares functional gate result for STG oc15 ROM (pass=true; zero errors, bad_cache=0)'),
    (base + 'ares-v31-oc15pad/checked/result.json',
     'Ares functional gate result for checked oc15pad ROM (pass=true; 64 generations, texture_pixels_checked=4,903,580 incl. +2,359,296 odd-row comparisons, snapshot 65,536 cells, zero RSP/V20/quant/float/int32/texture errors, all_rsp_ok=true, v20_scatter_ok=true, bad_cache=0)'),
    (base + 'ares-v31-oc15pad/stg/result.json',
     'Ares functional gate result for STG oc15pad ROM (pass=true; zero errors, bad_cache=0)'),
]

existing = {s['path'] for s in m['sources']}
for path, desc in new_sources:
    if not (root / path).exists():
        raise SystemExit(f'missing source path: {path}')
    if path in existing:
        continue
    m['sources'].append({'path': path, 'description': desc})

m['data_as_of'] = '2026-12-24T09:50:00+00:00'
m['evidence_class'] = ('MEASURED-PHYS-USB stage totals and 187-A oc15pad trace; 188-A oc15pad physical checked run through deadline cut '
                       '(frame 3840/step 1279); 181-A oc15, 170-A oc11, 167-A oc10, 164-A oc8, 161-A oc7, 158-A oc6 physical checked '
                       'runs through deadline cuts; 129-A b1 long checked-physical reference; macro split from fresh 189-A oc15pad '
                       'CPU_PROFILE per-step proportions scaled to the 187-A physical macro total; fine windows SIM-PIPE-UNVALIDATED; '
                       'schedule SIM-UNVALIDATED; Ares functional gate only')

mp.write_text(json.dumps(m, indent=2) + '\n')
print('manifest updated: sources', len(m['sources']), 'file', m['files'][0]['bytes'], m['files'][0]['sha256'])
