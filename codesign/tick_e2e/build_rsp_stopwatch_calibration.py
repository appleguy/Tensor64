"""Fold the physical rsp_stopwatch_probe and rsp_lane_sum_probe captures into rsp_stopwatch_calibration.json."""
import json
import statistics as st
from pathlib import Path

if __package__:
    from .physical_inputs import calibration
else:  # Direct invocation from an archived build recipe.
    from physical_inputs import calibration

ROOT = Path('/Volumes/NVM/Tensor64-Private/working')
PROBES = {'rsp_stopwatch_probe': ['run_20261024_1901', 'rep_20261116_1', 'rep_20261116_2'],
          'rsp_lane_sum_probe': ['run_20261024_2056', 'rep_20261116_1', 'rep_20261116_2']}
HZ = 46875000


def slopes(a):
    if 'slope_ticks_per_tile_mean' in a:
        return a['slope_ticks_per_tile_mean']
    return a['slopes_cpu_count_ticks_per_2048mac_tile']


def build():
    out = {'unit': 'CP0 ticks (46.875 MHz) per 2048-MAC RSP GEMV tile, outer setup included; 3 physical captures per probe',
           'evidence': 'MEASURED-PHYS, reproduced 2026-10-24 and 2026-11-16', 'source': str(ROOT), 'probes': {}}
    for probe, runs in PROBES.items():
        an = {r: json.loads(calibration(ROOT / probe / r / 'capture.analysis.json')) for r in runs}
        arms = list(slopes(an[runs[0]]))
        vals = {a: [slopes(an[r])[a] for r in runs] for a in arms}
        out['probes'][probe] = {
            'rom_sha256': an[runs[0]]['rom_sha256'], 'captures': runs,
            'ticks_per_tile': {a: {'mean': st.mean(v), 'min': min(v), 'max': max(v),
                                   'spread_pct': 100 * (max(v) - min(v)) / st.mean(v)} for a, v in vals.items()}}
    return out


if __name__ == '__main__':
    Path(__file__).with_name('rsp_stopwatch_calibration.json').write_text(json.dumps(build(), indent=2, sort_keys=True) + '\n')
