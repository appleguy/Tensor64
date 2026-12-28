"""Restore the accepted absolute V6VB control PC with unreachable text fill."""
import re
import sys

section = r"(^\s*\.section\s+\.text\.project_blocked,[^\n]*\n)"
asm, count = re.subn(section, r"\1\t.space 0x1c0\n", sys.stdin.read(), flags=re.MULTILINE)
if count != 1:
    raise ValueError("expected exactly one V6VB control section")
sys.stdout.write(asm)
