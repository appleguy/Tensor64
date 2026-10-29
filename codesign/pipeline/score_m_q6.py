"""HOST: fail-closed comparison of the immutable M freeze and Q6 diagnostics.

No model execution, scaling, subtraction, fitting or console access. These are
different experiments; an accepted capture does not make them comparable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FREEZE = "docs/research_notes/2026-10-29_tick_pipeline_predictions_v1.json"
COMMIT = "f8c634b8db5d08b35e58210b6ba3d079d88341f4"
FREEZE_SHA = "999d0bbcefb5fd82f13da65c219690faa51101295d5409e1d763009065c34ebb"
BASE = Path('/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-root-cause-sco131-hostonly-v1')
ROM_SHA = "f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc"
CAPTURES = {
    'lead-runner': 'b2a0ce642bc832977b6e85cfb75cba9ca1bbe349ee9241faf821eb710cd6c200',
    'lead-runner-boot2': 'bbd67dd7853e4719e67ea9c2d9b04f32c4d87e80975c5bde24c7b62f761eea51',
}
MISMATCHES = [
    'Frozen source is standalone rsp_multipos.S, not the Q6 RSPQ overlay.',
    'Frozen work is 64 repetitions of 32x64; Q6 work is eight 32x64 column groups (32x512).',
    'Frozen timer is launch-to-HALT without timed DMA; Q6 includes eight RSPQ commands, DMA and output drain.',
    'Frozen reuse=0/1 are not a preregistered mapping to Q6 A/S/N; no N prediction exists.',
    'Q6 correctness acceptance is diagnostic; its own timing prediction remains NOT_REGISTERABLE.',
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_freeze():
    data = (ROOT / FREEZE).read_bytes()
    archived = subprocess.check_output(['git', 'show', COMMIT + ':' + FREEZE], cwd=ROOT)
    if data != archived or sha(data) != FREEZE_SHA:
        raise ValueError('frozen prediction changed; capture not opened')
    p = json.loads(data)
    source = subprocess.check_output(['git', 'show', COMMIT + ':' + p['source']], cwd=ROOT)
    if sha(source) != p['source_sha256']:
        raise ValueError('archived source binding failed')
    return p


def fields(line):
    parts = line.split(',')[2:]
    pairs = [s.split('=', 1) for s in parts]
    if any(len(x) != 2 for x in pairs) or len({x[0] for x in pairs}) != len(pairs):
        raise ValueError('bad/duplicate fields')
    return dict(pairs)


def validate_samples(raw, oracle):
    lines = raw.decode('utf-8', errors='strict').splitlines()
    starts = [fields(s) for s in lines if s.startswith('T64MPQ,START,')]
    done = [fields(s) for s in lines if s.startswith('T64MPQ,DONE,')]
    if len(starts) != 1 or done != [{'ok': '1', 'samples': '128', 'mailbox': '1'}]:
        raise ValueError('incomplete capture')
    if lines.count('T64BENCH,SAVE_DMA_COMPLETE,DONE') != 1:
        raise ValueError('missing completion')
    start = starts[0]
    if tuple(start[k] for k in ('rows', 'columns', 'k_groups', 'commands_per_sample', 'scope')) != (
            '32', '512', '8', '8', 'first_rspq_write_through_rspq_wait_after_output_dma'):
        raise ValueError('unexpected Q6 experiment')
    rows = [fields(s) for s in lines if s.startswith('T64MPQ,SAMPLE,')]
    expected = [(f, m, s, t) for f in range(4) for m in (1, 2, 4, 8)
                for t, a in enumerate('ASSA') for s in (a, 'N')]
    if [(int(r['fixture']), int(r['m']), r['schedule'], int(r['trial'])) for r in rows] != expected:
        raise ValueError('missing/duplicate/reordered rows')
    for r in rows:
        spec = oracle['by_m'][r['m']]
        expected_hash = spec['zero'] if r['schedule'] == 'N' else spec['fixtures'][int(r['fixture'])]
        if r['hash'] != expected_hash or r['errors'] != '0' or r['commands'] != '8' or int(r['ticks']) <= 0:
            raise ValueError('oracle/command/timing validation failed')
    return start, rows


def build_score():
    prediction = read_freeze()  # MUST precede every capture read.
    oracle_path = ROOT / 'benchmarks/n64/rsp_multipos_i4_probe/q6_expected_output_hashes.json'
    oracle_data = oracle_path.read_bytes()
    boots = []
    for name, expected_sha in CAPTURES.items():
        p = BASE / name / 'usb_raw.bin'
        raw = p.read_bytes()
        if sha(raw) != expected_sha:
            raise ValueError('accepted capture digest changed')
        start, rows = validate_samples(raw, json.loads(oracle_data))
        receipt_path = p.parent / 'run.json'
        receipt_data = receipt_path.read_bytes()
        run = json.loads(receipt_data)
        if (run['capture_sha256'] != expected_sha or run['status'] != 'complete'
                or run['q6_run_token'] != start['run_token'] or not run['byte_for_byte_match']
                or run['rom_sha256'] != ROM_SHA or not run['host_debug_listener']['passive']
                or run['post_upload_readback']['sha256'] != ROM_SHA):
            raise ValueError('accepted historical receipt mismatch')
        # Check actual readback bytes, not only the receipt's statement.
        readback = p.parent / 'uploaded_rom_readback.z64'
        if sha(readback.read_bytes()) != ROM_SHA:
            raise ValueError('ROM readback bytes mismatch')
        medians = {str(m): {s: statistics.median([int(r['ticks']) for r in rows
                   if r['m'] == str(m) and r['schedule'] == s]) for s in 'ASN'} for m in (1, 2, 4, 8)}
        boots.append({'boot': name, 'capture': str(p), 'capture_sha256': expected_sha,
                      'run_receipt_sha256': sha(receipt_data), 'rom_sha256': ROM_SHA,
                      'samples': len(rows), 'oracle_errors': 0,
                      'median_count_ticks_all_fixtures': medians,
                      'median_count_ticks_fixture0': {str(m): {s: statistics.median([
                          int(r['ticks']) for r in rows if r['m'] == str(m) and r['schedule'] == s
                          and r['fixture'] == '0']) for s in 'ASN'} for m in (1, 2, 4, 8)}})
    return {'evidence': 'HOST lineage audit / SIM freeze / accepted diagnostic PHYS / UNCLEAN',
            'verdict': 'INELIGIBLE_EXPERIMENT_MISMATCH', 'frozen_commit': COMMIT,
            'frozen_sha256': FREEZE_SHA, 'frozen_source_sha256': prediction['source_sha256'],
            'oracle_sha256': sha(oracle_data), 'frozen_bound': prediction['scoring_convention'],
            'cases': [{'case': r['case'], 'prediction_count_ticks': r['count_ticks'],
                       'physical_median_count_ticks': None, 'signed_error_pct': None,
                       'pass_case_2pct': None, 'status': 'NO_MATCHING_ACCEPTED_CAPTURE'}
                      for r in prediction['cases']],
            'mismatch_reasons': MISMATCHES, 'q6_diagnostic_summary_only': boots,
            'no_tuning': True, 'no_model_change': True, 'independent_review': False,
            'residuals': ['Neither scaling by 8/64 nor subtracting N was frozen; neither is performed.',
                          'Q6 timing fields are exposed now; a later prediction is not blind for these cells.',
                          'Raw captures remain private; historical acceptance is not a new strict timing receipt.',
                          'One console/two boots, no independent Count calibration; non-exhaustive evidence.',
                          'No training, lockbox, clean-data, model-quality, speed or fit claim.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('refusing to overwrite score')
    result = build_score()
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'verdict': result['verdict'], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
