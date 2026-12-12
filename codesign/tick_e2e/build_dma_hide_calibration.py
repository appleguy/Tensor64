"""Fold the four physical rsp_dma_hide_probe captures into dma_hide_calibration.json."""
import json
import statistics as st
from pathlib import Path

if __package__:
    from .physical_inputs import calibration
else:  # Direct invocation from an archived build recipe.
    from physical_inputs import calibration

ROOT = Path('/Volumes/NVM/Tensor64-Private/working/rsp_dma_hide_probe')
RUNS = ['run_20261024_192136', 'run_20261024_192215', 'rep_20261116_1', 'rep_20261116_2']
HZ = 46875000
ARMS = ['nodma', 'pf8', 'pf', 'pfact', 'pfout', 'pfout8', 'pfhide', 'prod', 'all']


def build():
    runs = {r: json.loads(calibration(ROOT / r / 'capture.analysis.json')) for r in RUNS}
    slopes = {a: [runs[r]['slope_ticks_per_tile_mean'][a] for r in RUNS] for a in ARMS}
    mean = {a: st.mean(v) for a, v in slopes.items()}
    return {
        'domain': 'RSP tile loop, per-tile CP0 ticks (46.875 MHz) by DMA arm; 4 physical captures, same ROM',
        'rom_sha256': runs[RUNS[0]]['rom_sha256'],
        'provenance': {'captures': RUNS, 'evidence': 'MEASURED-PHYS, reproduced across 2026-10-24 and 2026-11-16',
                       'source': str(ROOT)},
        'ticks_per_tile': {a: {'mean': mean[a], 'min': min(slopes[a]), 'max': max(slopes[a]),
                               'spread_pct': 100 * (max(slopes[a]) - min(slopes[a])) / mean[a]} for a in ARMS},
        'derived_ticks': {'dma_issue_path': mean['pf8'] - mean['nodma'],
                          'transfer_exposure_1kib': mean['pf'] - mean['pf8'],
                          'activation_only': mean['pfact'] - mean['nodma'],
                          'output_dma_per_tile': mean['pfout'] - mean['nodma'],
                          'output_dma_per_8_tiles': mean['pfout8'] - mean['nodma'],
                          'production_arm': mean['prod'] - mean['nodma']},
    }


if __name__ == '__main__':
    Path(__file__).with_name('dma_hide_calibration.json').write_text(json.dumps(build(), indent=2, sort_keys=True) + '\n')
