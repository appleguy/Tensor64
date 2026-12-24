#!/bin/bash
# lay.sh TRACE_DIR BUILD_TREE OUT SECONDS PROGRAM...: order the code and static buffers of each PROGRAM of a built tree by a cache
# trace (order.c: exact replay of both direct-mapped caches, no added RAM), relink from the tree's own object files, so only
# addresses change, and write OUT/PROGRAM-rom.z64. TRACE_DIR comes from trace.sh. A layout belongs to one build: run it again
# after any code change. BUILD_TREE is a step5 build tree (obj/, img, state.bin, mkrom.py). Nothing goes to a card or console.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); T=$(cd "$1" && pwd); B=$(cd "$2" && pwd); O=$3; SEC=$4; shift 4
export N64_INST=${N64_INST:-$HOME/.local/share/n64-toolchain}; N=$N64_INST
[ -s "$T/trace.bin" ] || { echo "STOP: no trace in $T"; exit 3; }
test ! -e "$O"; mkdir -p "$O"; O=$(cd "$O" && pwd)
cc -O3 -o "$O/order" "$H/order.c" -lpthread -lm
export SLACKW=${SLACKW:-8} LAUNCH=$("$N/bin/mips64-elf-nm" "$T/obj/demotest.elf" | awk '/ __rsp_run_async$/ {print substr($1, length($1) - 7)}')
mkdir "$O/build"; for f in "$B"/*; do case ${f##*/} in run-*|*.z64) ;; *) cp -cRp "$f" "$O/build/" ;; esac; done   # APFS clones, no second copy of img/
(cd "$O/build/obj" && shasum *.o) > "$O/objects.sha"
one() { local p=$1 d=$O/lay-$1; mkdir -p "$d"; "$H/map.sh" "$T" "$B" "$p" "$d/map.txt" 2> "$d/map.log"
    nice -n 10 "$O/order" i "$d/map.txt" "$d/code.o" $((SEC / 3)) 4 1 "$T/trace.bin" > "$d/i.log" & local i=$!
    nice -n 10 "$O/order" d "$d/map.txt" "$d/data.o" "$SEC" 4 1 "$T/trace.bin" > "$d/d.log"; wait $i; }
pids=(); for p in "$@"; do one "$p" & pids+=($!); done; for x in "${pids[@]}"; do wait "$x"; done
for p in "$@"; do d=$O/lay-$p; E=$("$N/bin/mips64-elf-nm" "$B/obj/$p.elf" | awk '/ __text_end$/ {print substr($1, length($1) - 5)}')
    python3 "$H/mkld.py" "$N/mips64-elf/lib/n64.ld" "$d/n64.ld" "t=$d/code.o:$E" "b=$d/data.o"; rm -f "$O/build/obj/$p.elf"
    (cd "$O/build" && make "$p.z64" N64_LDFLAGS="-g -L$N/mips64-elf/lib -ldragon -lm -ldragonsys -T$d/n64.ld --gc-sections --wrap __do_global_ctors" > "$d/make.log" 2>&1 \
        && python3 mkrom.py "$p.z64" img "$O/$p-rom.z64" ${MKROM_ARGS:---state state.bin --tok .} > /dev/null) || { tail -20 "$d/make.log"; exit 1; }
    python3 "$H/units.py" "$O/build/obj/$p.map" > "$d/units.txt"; echo "== $p"; awk 'NR==1' "$d/i.log" "$d/d.log"; tail -qn1 "$d/i.log" "$d/d.log"
    python3 "$H/check.py" "$d/units.txt" "$d/code.o" "$d/data.o"
    for t in "$B" "$O/build"; do echo "$t" $("$N/bin/mips64-elf-nm" "$t/obj/$p.elf" | awk '/ (__bss_end|__text_end|__bss_start)$/ {print $3, $1}'); done; done
(cd "$O/build/obj" && shasum *.o) | cmp - "$O/objects.sha" || { echo "STOP: relinking rebuilt an object file"; exit 1; }
echo "object files unchanged"; (cd "$O" && shasum -a 256 *-rom.z64)
