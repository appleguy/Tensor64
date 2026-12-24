#!/bin/bash
# map.sh TRACE_DIR BUILD_TREE PROGRAM OUT: secs.py for the traced demotest and the build's PROGRAM. Called by lay.sh.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); N=$N64_INST; m=$1/obj/demotest.map
L=$(python3 -c "import re; print(' '.join(sorted(set(re.findall(r'(\S+\.a)\(', open('$m').read())))))")
python3 "$H/secs.py" "$m" "$2/obj/$3.map" "$N/bin/mips64-elf-objdump" "$1/obj/demotest.o" "$2/obj/$3.o" $L > "$4"
