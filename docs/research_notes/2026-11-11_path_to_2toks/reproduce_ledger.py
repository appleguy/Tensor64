"""Read-only derivation of trained-fast physical receipts; no console access.

Private input files remain private. Output contains derived summaries and hashes,
not raw logs, models, input text, or copied receipts.
"""
import hashlib
import json
from pathlib import Path
import re
import statistics

ROOT = Path('/Volumes/NVM/Tensor64-Private/working')
NAMES = ('t64_gate_guest_fast_profile_run1', 't64_gate_guest_fast_profile_run2',
         't64_gate_guest_fast_profile_counter_final')
FIELDS = ('total_ticks', 'model_stage_ticks', 'engram_ticks', 'sd_job_ticks',
          'sd_pi_wait_ticks', 'other_ticks')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(name):
    directory = ROOT / name
    result = directory / 'result.json'
    telemetry = directory / 'telemetry.txt'
    inputs = directory / 'inputs.json'
    data = json.loads(result.read_text())
    pins = json.loads(inputs.read_text())
    rows = data['tokens']
    assert data['passed'] and data['physical'] and not data['synthetic_untrained']
    assert not data['mismatches'] and len(rows) == 128
    hz = {int(row['ticks_per_sec']) for row in rows}
    assert hz == {46875000}
    scale = len(rows) * next(iter(hz)) / 1000
    for row in rows:
        assert int(row['total_ticks']) == sum(int(row[key]) for key in FIELDS[1:])
    text = telemetry.read_text()
    assert 'X5_PI_FAST,lat=5,pwd=4,pgs=15,rls=0' in text
    io = re.search(r'G3_PROFILE_IO,tokens=(\d+),pi_bytes=(\d+),pi_wait_ticks=(\d+),pi_window_ticks=(\d+)', text)
    assert io and int(io[1]) == len(rows)
    busy = re.search(r'G3_BUSY_CHAIN,bins_ticks=([0-9:]+)', text)
    bins = [int(value) / scale for value in busy[1].split(':')]
    assert len(bins) == 4
    means = {key.removesuffix('_ticks') + '_ms': sum(int(row[key]) for row in rows) / scale for key in FIELDS}
    chain = bins[2] + bins[3]
    return {
        'class': 'MEASURED', 'scope': 'physical trained fast-PI profiled ROM',
        'path': str(directory), 'source_sha256': {p.name: sha(p) for p in (result, telemetry, inputs)},
        'rom_sha256': pins['rom_sha256'], 'model_sha256': pins['model_sha256'],
        'expected_sha256': pins['expected_sha256'], 'tokens': len(rows),
        'physical': True, 'synthetic': False, 'receipt_passed': True,
        'cp0_hz': next(iter(hz)), 'bucket_means': means,
        'chain_bytes_per_token': int(io[2]) / len(rows),
        'chain_pi_wait_ms': int(io[3]) / scale,
        'chain_pi_observed_window_ms': int(io[4]) / scale,
        'sampler_cpu_observed_ms': int(data['t75_sampler']['total_ticks']) / scale,
        'busy_bin_ms': dict(zip(('neither_flag', 'queue_wait_only', 'chain_only', 'chain_and_queue_wait'), bins)),
        'software_chain_window_union_ms': chain,
        'software_queue_wait_union_ms': bins[1] + bins[3],
        'software_chain_window_coverage_pct': chain / means['total_ms'] * 100,
        'busy_bin_sum_minus_wall_ms': sum(bins) - means['total_ms'],
        'warning': 'PI issue/completion observations and CPU queue waits are overlapping windows, not exclusive bus/RSP utilization; bins have different sampled boundaries from token totals.'
    }


def main():
    runs = [summarize(name) for name in NAMES]
    baseline = runs[-1]
    print(json.dumps({
        'schema': 'path_to_2toks_ledger_v1', 'runs': runs,
        'derived_estimates': {
            'class': 'ESTIMATED',
            'measured_window_data_only_pi_ms': baseline['chain_bytes_per_token'] * 2.407765 / 46875,
            'logical_chain_bytes_minus_window_bytes': 13786880 - baseline['chain_bytes_per_token'],
            'twenty_request_setup_ms': 20 * 57.967 / 46875,
            'strict_headroom_plus_scratch_bytes': 16016 + 3584,
            'headroom_residency_data_only_saving_ceiling_ms': (16016 + 3584) * 2.407765 / 46875,
            'assumptions': 'PI-v2 isolated slope; no ISR/cache/contention; 20 logical transfers are modeled, not measured per-window. Residency ceiling assumes all headroom can hold useful streamed bytes.'
        }
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
