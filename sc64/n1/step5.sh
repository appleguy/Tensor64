#!/bin/bash
# step5.sh build EXPORT.npz NAME   pack the export, make the host references and the ROMs. No console use.
# step5.sh test NAME               both self-tests against the host, then every expert read at fast timing; needs the console free.
# step5.sh card NAME               after an exact test: put the Engram table and the demo ROM on the SD card.
# Runs on the Studio from repo/sc64/n1; the ROMs are built on mac.local. NAME is new for each export.
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd); I14=/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214
cmd=${1:?build, test or card}
if [ "$cmd" = build ]; then export_npz=${2:?export}; name=${3:?name}; else name=${2:?name}; fi
W=$I14/sc64/step5-$name; T=T64-build/n1-step5-$name; BASE=T64-build/n1-p14   # BASE: generated files the program needs (fatfs, options, prompts.bin)
TOKENIZER=/Volumes/sNVM/workspaces/Tensor64/research/custom-model-from-scratch-20261209/pebble-2k-tokenizer.json
mac() { ssh -o ServerAliveInterval=30 mac.local "bash -c '$1'"; }
case $cmd in
build)
    [ ! -e "$W" ] || { echo "STOP: $W exists"; exit 2; }
    for s in "$export_npz.sha256" "${export_npz%.npz}.sha256"; do
        if [ -f "$s" ]; then [ "$(awk '{print $1; exit}' "$s")" = "$(shasum -a 256 "$export_npz" | awk '{print $1}')" ] || { echo "STOP: $s does not match the export"; exit 3; }; echo "sidecar matches"; fi
    done
    python3 -I -B "$I14/../specialists/redteam/slice6-weights-20261222/host/check_export.py" "$export_npz" --expect 6eff533406b92096 || { echo "STOP: export check failed; the card keeps what it has"; exit 5; }
    mkdir -p "$W"
    python3 "$N/../image/pack_n1.py" "$export_npz" "$W/img"
    python3 "$N/gen_map.py" "$W/img" "$W/img/n1_map.h"
    python3 "$N/gen_vocab.py" "$TOKENIZER" "$N/demo-prompts.jsonl" "$W/vocab.h"
    python3 "$N/gen_expect.py" "$N" "$W/img" "$W/vocab.h" "$W/expect"
    mac "[ ! -e ~/$T ] && mkdir -p ~/$T/obj ~/$T/img && cd ~/$BASE && cp -R inc prompts.bin ~/$T/ && cp obj/{options,exact,fast}.inc ~/$T/obj/"
    scp -q "$N"/{Makefile,*.c,*.h,*.S,*.py,*.sh} "mac.local:$T/"
    scp -q "$W/img"/{cart.bin,resident.bin,engram_rows.bin,manifest.json,n1_map.h} "mac.local:$T/img/"
    scp -q "$W/img/n1_map.h" "$W/vocab.h" "mac.local:$T/"
    mac "cd ~/$T && export N64_INST=\$HOME/.local/share/n64-toolchain && { make demo.z64 demotest.z64 samptest.z64 expcheck.z64 > build.log 2>&1 || { tail -30 build.log; exit 1; }; } && for p in demo demotest samptest expcheck; do python3 mkrom.py \$p.z64 img \$p-rom.z64 | tail -1; done && ls -l *-rom.z64"
    echo "built: $W (references), mac.local:$T (ROMs)";;
test)
    scp -q "$N/run_console.sh" mac.local:T64-build/n1/
    for pair in demotest:greedy samptest:samp; do p=${pair%:*}
        mac "cd ~/T64-build/n1 && bash run_console.sh ~/$T/$p-rom.z64 ~/$T/run-$p"
        scp -q "mac.local:$T/run-$p/guest_usb.log" "$W/run-$p.log"
        python3 -I - "$W/expect-${pair#*:}.txt" "$W/run-$p.log" <<'PY'
import sys
def T(p): return {(f[1], f[2]): (f[3], f[4]) for f in (l.split() for l in open(p, errors='replace')) if f[:1] == ['T'] and len(f) > 4}
E, C = T(sys.argv[1]), T(sys.argv[2]); n = sum(C.get(k) == v for k, v in E.items())
print(sys.argv[2].split('/')[-1], 'expected', len(E), 'exact', n); sys.exit(not E or n < len(E))
PY
    done
    mac "cd ~/T64-build/n1 && T64_GUEST_DEADLINE=900 bash run_console.sh ~/$T/expcheck-rom.z64 ~/$T/run-expcheck"   # experts carry no data check: read all of them
    scp -q "mac.local:$T/run-expcheck/guest_usb.log" "$W/run-expcheck.log"; awk '/^(BAD|PASS|S,)/; /^S,err=none,bad=0/{ok=1} END{exit !ok}' "$W/run-expcheck.log"
    touch "$W/exact"; echo "both exact, every expert read right";;
card)
    [ -e "$W/exact" ] || { echo "STOP: no exact test for $name"; exit 4; }
    mac "cd ~/$T && bash sd_table.sh ~/$T/img && bash sd_demo.sh ~/$T/demo-rom.z64";;
*) echo "build, test or card"; exit 2;;
esac
