"""Append deterministic cartridge bytes at the probe's fixed PI address."""
import sys
from pathlib import Path
p = Path(sys.argv[1])
b = p.read_bytes()
payload = bytes((i*13+7)&255 for i in range(883328))
if len(b) == 0x200000 + len(payload) and b[0x200000:] == payload:
    raise SystemExit(0)
if len(b) > 0x200000:
    raise SystemExit('probe ROM overlaps PI payload')
p.write_bytes(b + bytes(0x200000-len(b)) + payload)
