#!/usr/bin/env python3
"""ANALYTIC 16K head component costs; deliberately no complete-model fit claim."""
import argparse
import json
from pathlib import Path
import subprocess

from run import REPO, digest, save, revision


def packed(rows, cols):
    if rows % 8 or cols % 64:
        raise ValueError('complete 8x64 tiles required')
    return rows * cols // 2 + (rows // 8) * (cols // 64) * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calculator', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipts = []
    def calc(*argv):
        proc = subprocess.run([str(args.calculator), *map(str, argv)], capture_output=True,
                              text=True, check=True)
        if proc.stderr.strip():
            raise ValueError('unexpected calculator stderr')
        receipts.append({'argv': list(map(str, argv)), 'stdout': proc.stdout.strip()})
        return proc.stdout.strip()
    rows = []
    for rank in (128, 192, 256):
        head = packed(rank, 512) + packed(16384, rank)
        # Existing source uses distinct logits, Q6 results, guarded raw output,
        # and two rank-indexed intermediates; no speculative alias credit.
        buffers = 8 * 16384 + 65536 + 128 + 8 * rank
        macs = int(calc('macs', 512, 128, 16384, rank, 0, 0).split()[0])
        if macs != rank * (512 + 16384):
            raise ValueError('head MAC mismatch')
        rsp_ms = float(calc('rsp', macs, 120.66).split()[0]) * 1000
        rsp_small_ms = float(calc('rsp', macs, 61.57).split()[0]) * 1000
        pi_ms = float(calc('pi', head, 19.46).split()[0]) * 1000
        rows.append({'evidence': 'ANALYTIC', 'rank': rank, 'head_payload_bytes': head,
             'head_live_buffers_bytes': buffers, 'resident_head_subtotal_bytes': head + buffers,
             'remaining_stretch_for_everything_else_bytes': 8357228 - head - buffers,
             'cart_head_backing_bytes': head, 'cart_separate_input_row_table_bytes': 4456448,
             'cart_input_plus_head_bytes': 4456448 + head, 'macs_per_token': macs,
             'resident_head_compute_ms': rsp_ms, 'small_command_rate_sensitivity_ms': rsp_small_ms,
             'streamed_head_pi_ms': pi_ms, 'serialized_streamed_head_service_ms': rsp_ms + pi_ms,
             'complete_model_rdram_bytes': None, 'complete_model_ms_per_token': None,
             'g3_fit': 'UNKNOWN: complete champion layout and schedule not established'})
    save(args.output, {'evidence': 'ANALYTIC', 'source_commit': revision(), 'rows': rows,
        'calculator_sha256': digest(args.calculator),
        'calculator_source_sha256': digest(REPO / 'tools/t64calc/main.go'), 'receipts': receipts,
        'constants': calc('consts'), 'g3_stretch_bytes': 8357228, 'g3_target_ms': 1000,
        'limits': ['head component arithmetic only; not a full-model live-set or schedule',
                   'cart includes one backing copy plus a separate full input table; excludes all other assets',
                   'RSP and PI anchors are extrapolated to new head shapes; service estimates exclude setup',
                   'serialized stream service assumes no overlap; not measured wall time',
                   'small-command sensitivity is a different measured feature domain, not a confidence bound',
                   'resident component includes distinct state buffers; streamed scratch remains backend dependent']})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
