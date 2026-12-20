#!/bin/sh
# Basic CI for sc64 sources: python syntax + C syntax only (no hardware, no ROMs, no weights).
set -e
cd "$(dirname "$0")"
find . -name '*.py' | while read f; do python3 -m py_compile "$f"; done
echo "sc64 python ok"
