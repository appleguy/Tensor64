"""Put unreachable fill before the native kernel without reordering input sections."""
import re
import sys

asm = sys.stdin.read()
section = r"(^\s*\.section\s+\.text\.project_decode,[^\n]*\n)"
asm, count = re.subn(section, r"\1\t.space 0x400\n", asm, flags=re.MULTILINE)
if count != 1:
    raise ValueError("expected one emitted native control section")
sys.stdout.write(asm)
