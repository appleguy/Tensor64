"""Apply the frozen preregistration screen (preregistration.md) to the physical rsp_pairing_ident capture."""
import json
import statistics as st
from pathlib import Path

if __package__:
    from .physical_inputs import calibration
else:  # Direct invocation from an archived build recipe.
    from physical_inputs import calibration

PROBE = Path(__file__).resolve().parents[2] / 'benchmarks/n64/rsp_pairing_ident_probe'
CAPTURE = Path('/Volumes/NVM/Tensor64-Private/working/rsp_pairing_ident_probe/run_20261116_1')


def screen():
    pred = json.loads((PROBE / 'predictions.frozen.json').read_text())
    ver = json.loads(calibration(CAPTURE / 'verify.json'))
    deltas = ver['paired_count_deltas']
    out = {'rom_sha256': ver['rom_sha256'], 'capture': str(CAPTURE), 'evidence': 'MEASURED-PHYS (2026-11-16, one console capture, strict integrity verify PASS)',
           'profiles': {}}
    for proj in pred['projections']:
        name = proj['name']
        if name not in deltas:
            continue
        for prof, row in proj['profiles'].items():
            n = row.get('nominal_count_delta') if isinstance(row, dict) else None
            if not n:
                out.setdefault('unpriced', {}).setdefault(prof, []).append(name)
                continue
            proj_delta = n['numerator'] / n['denominator']
            res = [d - proj_delta for d in deltas[name]]
            med = st.median(res)
            thresh = max(16, 0.1 * abs(proj_delta))
            same = all(r > 0 for r in res) or all(r < 0 for r in res)
            out['profiles'].setdefault(prof, {})[name] = {
                'projected': proj_delta, 'measured_median': st.median(deltas[name]),
                'median_residual': med, 'contradicted': bool(same and abs(med) > thresh)}
    for prof, rows in out['profiles'].items():
        out.setdefault('summary', {})[prof] = {'cases': len(rows), 'contradicted': sum(r['contradicted'] for r in rows.values()),
                                              'median_abs_residual': st.median(abs(r['median_residual']) for r in rows.values())}
    return out


if __name__ == '__main__':
    r = screen()
    Path(__file__).with_name('rsp_pairing_physical_screen.json').write_text(json.dumps(r, indent=2, sort_keys=True) + '\n')
    print(json.dumps(r['summary'], indent=1))
