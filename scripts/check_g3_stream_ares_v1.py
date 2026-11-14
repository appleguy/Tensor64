#!/usr/bin/env python3
"""Check a G3 emulator SRAM capture against its actual CPU-oracle build."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_grouped_stream_physical import read_crc_checked_payload, exactly


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, required=True, help='g5l2 build directory')
    ap.add_argument('--sram', type=Path, required=True)
    a = ap.parse_args()
    manifest = json.loads((a.build / 'manifest.json').read_text())
    expected = json.loads((a.build / 'expected.json').read_text())['cases']['p5_steady']
    text, envelope = read_crc_checked_payload(a.sram.read_bytes(), build=a.build)
    rows = text.splitlines()
    if 'T64BENCH,X5V6_EMU,cart_init=skipped,cases=p5_steady_rep0' not in rows:
        raise ValueError('not the scoped Ares p5_steady build')
    if 'STATUS,heldout_x5_v6,passed' not in rows or 'T64BENCH,X5V6_DONE,1' not in rows:
        raise ValueError('guest did not complete successfully')
    if f"T64BENCH,W7_BUILD,id={manifest['rom_build_id']}" not in rows:
        raise ValueError('guest build ID differs from oracle build')
    tok = exactly(rows, 'T64BENCH,E2E_TOK,', 4)
    for i, (record, want) in enumerate(zip(tok, expected, strict=True)):
        if (record['case'] != 'p5_steady' or record['i'] != str(i) or
            int(record['id']) != want['token_id'] or record['crc'].lower() != want['logits_crc32'].lower()):
            raise ValueError(f'guest/CPU-oracle mismatch at token {i}')
    alloc = exactly(rows, 'T64BENCH,G3_ALLOC,', 1)[0]
    final = exactly(rows, 'T64BENCH,X5_FINAL,', 1)[0]
    if int(alloc['head_bytes']) != 1089792 or int(alloc['resident_bytes']) >= 100000:
        raise ValueError('factor allocation or compact resident size is unexpected')
    print(json.dumps({'class': 'ARES functional, not physical timing or fit',
                      'status': 'PASS', 'matched_tokens_and_logits_crc': 4,
                      'context': manifest['context_tokens'], 'allocation': alloc,
                      'sampled_rdram_highwater_bytes': int(final['rdram_highwater_bytes']),
                      'envelope': envelope}, sort_keys=True))


if __name__ == '__main__':
    main()
