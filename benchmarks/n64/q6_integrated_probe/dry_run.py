#!/usr/bin/env python3
"""HOST artifact preflight and recipe printer. Has no execution/device mode."""
import argparse
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()  # Reject --execute and every device option.
    receipt=json.loads((HERE/'build_receipt.json').read_text())
    for name,entry in receipt['artifacts'].items():
        raw=(HERE/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['sha256'] or len(raw)!=entry['bytes']:
            raise SystemExit('REJECTED artifact: '+name)
    for name,digest in receipt['source_sha256'].items():
        if hashlib.sha256((HERE/'source'/name).read_bytes()).hexdigest()!=digest:raise SystemExit('REJECTED source: '+name)
    print('HOST / UNCLEAN — DRY_RUN_ONLY=1; NO_SC64_ACCESS')
    print('ROM_SHA256='+receipt['artifacts']['q6_integrated.z64']['sha256'])
    print('BUILD_ID='+receipt['build_id'])
    print('PREREGISTRATION_SHA256='+receipt['preregistration_sha256'])
    print((HERE/'CONSOLE_RECIPE.md').read_text())
if __name__=='__main__':main()
