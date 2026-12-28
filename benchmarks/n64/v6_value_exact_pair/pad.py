"""Keep the V6VT blocked control at its original instruction address."""
import re
import sys

section = r"(^\s*\.section\s+\.text\.project_blocked,[^\n]*\n)"
asm, count = re.subn(section, r"\1\t.space 0x5c0\n", sys.stdin.read(), flags=re.MULTILINE)
if count != 1:
    raise ValueError("expected exactly one V6VT blocked control section")
sys.stdout.write(asm)
