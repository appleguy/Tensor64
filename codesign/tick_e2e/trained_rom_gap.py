"""Reproduce the physical phase comparison and conditional PI service estimates."""
import json
import re
from pathlib import Path

ROOT = Path('/Volumes/NVM/Tensor64-Private/working')
BASE = ROOT / 'g3_synth_champion_v1/runtime_binding/t75_pass28c_default_run_v1'
TRAINED = ROOT / 't64_gate_guest_dev_physical_run2'
HZ_MS = 46875

def read_run(path):
    data = json.loads((path / 'result.json').read_text())
    if not data['passed'] or len(data['tokens']) != 128:
        raise ValueError(f'invalid physical receipt: {path}')
    rows = data['tokens']
    fields = ('total_ticks', 'model_stage_ticks', 'engram_ticks', 'sd_job_ticks', 'sd_pi_wait_ticks', 'other_ticks')
    means = {k: sum(int(t[k]) for t in rows) / len(rows) / HZ_MS for k in fields}
    line = re.search(r'G3_PROFILE_IO,tokens=(\d+),pi_bytes=(\d+),pi_wait_ticks=(\d+),pi_window_ticks=(\d+)', (path / 'telemetry.txt').read_text())
    if not line or int(line[1]) != len(rows):
        raise ValueError(f'missing profile: {path}')
    means.update(pi_bytes=int(line[2]) / len(rows), pi_wait_ms=int(line[3]) / len(rows) / HZ_MS,
                 pi_window_ms=int(line[4]) / len(rows) / HZ_MS)
    return means

def main():
    a, b = read_run(BASE), read_run(TRAINED)
    fast_ticks_per_byte = 2.407765
    slow_fast_ratio = 207422 / 157872
    output = {'baseline': a, 'trained': b,
              'deltas': {k: b[k] - a[k] for k in a},
              'pi_rate_service_delta_ms': b['pi_bytes'] * fast_ticks_per_byte * (slow_fast_ratio - 1) / HZ_MS,
              'pi_byte_service_delta_ms': (b['pi_bytes'] - a['pi_bytes']) * fast_ticks_per_byte / HZ_MS,
              'pi_curve_setup_ticks_per_request': 57.967,
              'pi_estimate_note': 'data-only service estimates, not additive wall times; request counts and overlap unknown'}
    output['unexplained_after_raw_pi_ms'] = output['deltas']['total_ticks'] - output['pi_rate_service_delta_ms'] - output['pi_byte_service_delta_ms']
    print(json.dumps(output, indent=2))

if __name__ == '__main__':
    main()
