"""Append private trained PI records at the probe cartridge address."""
import sys
from pathlib import Path
p = Path(sys.argv[1])
b = p.read_bytes()
payload = Path(sys.argv[2]).read_bytes()
if len(b) == 0x200000 + len(payload) and b[0x200000:] == payload:
    raise SystemExit(0)
if len(b) > 0x200000:
    raise SystemExit('probe ROM overlaps PI payload')
p.write_bytes(b + bytes(0x200000-len(b)) + payload)
