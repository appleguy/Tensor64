#!/usr/bin/env python3
"""Revalidate a saved G3 physical capture using its checked extent map and assets.

The legacy X5 verifier assumes physical LBA == 8192 + file offset and does not
set the G3 host replay asset directory; neither assumption holds here. This
adapter leaves its other checks unchanged and preserves the original report.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality import verify_heldout_x5_v6 as verifier
from scripts.verify_grouped_stream_physical import read_crc_checked_payload
from configure_sol11 import validate_extents, BASE_MIN


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('build', type=Path)
    ap.add_argument('capture', type=Path)
    ap.add_argument('output', type=Path, help='new directory; original capture is not changed')
    args = ap.parse_args()
    build, capture, out = (p.resolve() for p in (args.build, args.capture, args.output))
    manifest = json.loads((capture / 'manifest.json').read_text())
    extents = validate_extents(manifest['engram_layout']['sector_extents'])
    original_lookup = verifier.real_lookup
    def mapped_lookup(*pos, **kwargs):
        lba, ent = original_lookup(*pos, **kwargs)
        offset = lba - BASE_MIN
        if offset < 0: raise ValueError('logical LBA before bank')
        for start, size in extents:
            if offset < size: return start + offset, ent
            offset -= size
        raise ValueError('logical LBA past bank')
    verifier.real_lookup = mapped_lookup
    os.environ['T64_G3_ASSETS'] = str(build / 'build/obj/fsroot')
    text, sram = read_crc_checked_payload((capture / 'capture/telemetry.sav').read_bytes())
    if text != (capture / 'telemetry.txt').read_text():
        raise ValueError('saved telemetry differs from CRC-checked SRAM payload')
    out.mkdir(parents=True, exist_ok=False)
    proj_path = build / 'engram_proj.bin'
    proj = proj_path.read_bytes() if proj_path.exists() else None
    ok, errors, extras = verifier.validate_capture(manifest, text, (capture / 'guest_usb.log').read_text(), proj,
                                                   verifier.load_prompt_ids(build), out, build)
    pin = json.loads((capture / 'pin.json').read_text())
    if not pin.get('all_modules_match'):
        ok = False; errors.append('original capture module pin mismatch')
    result = {'passed': ok, 'errors': errors, 'sram_meta': sram,
              'synthetic_untrained': True, 'physical': True, 'teacher_forced': True, **extras}
    (out / 'strict.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'passed': ok, 'errors': errors, 'report': str(out / 'strict.json')}, indent=2))
    if not ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
