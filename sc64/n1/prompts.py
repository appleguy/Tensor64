#!/usr/bin/env python3
"""prompts.py OUT.bin TOTAL ids.json...   pack prompt id lists (JSON list per argument) for token.c"""
import json, struct, sys
P = [json.loads(a) for a in sys.argv[3:]]; T = int(sys.argv[2])
b = struct.pack('>I', len(P))+b''.join(struct.pack(f'>{2+len(p)}I', len(p), T, *p) for p in P); assert len(b) <= 4096
open(sys.argv[1], 'wb').write(b.ljust(4096, b'\0'))
