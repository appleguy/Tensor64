#!/bin/bash
# step5.sh build EXPORT.npz NAME   pack the export, make the host references and the ROMs. No console use.
# step5.sh test NAME               both self-tests against the host, then every expert read at fast timing; needs the console free.
# step5.sh card NAME               after an exact test: put the Engram table and the demo ROM on the SD card.
# Runs on the Studio from repo/sc64/n1; the ROMs are built on mac.local. NAME is new for each export.
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd); I14=/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214
cmd=${1:?build, test or card}
if [ "$cmd" = test ]; then rm -f "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/step5-${2:?name}/exact"; fi   # a new test starts unproven
if [ "$cmd" = soak ]; then scp -q "$N/run_console.sh" mac.local:T64-build/n1/; fi
if [ "$cmd" = build ]; then export_npz=${2:?export}; name=${3:?name}; else name=${2:?name}; fi
W=$I14/sc64/step5-$name; T=T64-build/n1-step5-$name; BASE=T64-build/n1-p14   # BASE: generated files the program needs (fatfs, options, prompts.bin)
TOKENIZER=/Volumes/sNVM/workspaces/Tensor64/research/custom-model-from-scratch-20261209/pebble-2k-tokenizer.json
mac() { ssh -o ServerAliveInterval=30 mac.local "bash -c '$1'"; }
run() { # ROM RUN LOG DEADLINE
    local d=run-$2-$(date +%m%d-%H%M%S) last
    mac "cd ~/T64-build/n1 && T64_GUEST_DEADLINE=$4 bash run_console.sh ~/$T/$1-rom.z64 ~/$T/$d"
    last=$(mac "ls -dt ~/$T/$d ~/$T/$d-r? 2>/dev/null | head -1"); [ -n "$last" ] || { echo "STOP: no run folder for $2"; exit 6; }
    rm -f "$3"; scp -q "mac.local:$last/guest_usb.log" "$3"; }
case $cmd in
build)
    [ ! -e "$W" ] || { echo "STOP: $W exists"; exit 2; }
    for s in "$export_npz.sha256" "${export_npz%.npz}.sha256"; do
        if [ -f "$s" ]; then [ "$(awk '{print $1; exit}' "$s")" = "$(shasum -a 256 "$export_npz" | awk '{print $1}')" ] || { echo "STOP: $s does not match the export"; exit 3; }; echo "sidecar matches"; fi
    done
    python3 -I -B "$N/check_export.py" "$export_npz" --expect "${T64_EXPECT:-6eff533406b92096}" || { echo "STOP: export check failed; the card keeps what it has"; exit 5; }
    mkdir -p "$W"
    if [ "${T64_ROWS8:-}" = 1 ]; then   # 8-bit table rows: the 16-bit image stays in img16
        python3 "$N/../image/pack_n1.py" "$export_npz" "$W/img16"; python3 "$N/../image/rows8.py" "$W/img16" "$W/img"
    else python3 "$N/../image/pack_n1.py" "$export_npz" "$W/img"; fi
    python3 "$N/gen_map.py" "$W/img" "$W/img/n1_map.h"
    python3 "$N/gen_vocab.py" "$TOKENIZER" "$N/demo-prompts.jsonl" "$W/vocab.h"
    python3 "$N/gen_expect.py" "$N" "$W/img" "$W/vocab.h" "$W/expect"
    # the state after each built-in prompt, stored in the ROM so the first word comes at once; made anew with every build (weights, prompts, layout)
    cc -O3 -std=gnu11 -ffp-contract=off -I "$N" -I "$W/img" -I "$W" "$N/host_state.c" -lm -o "$W/host_state"
    "$W/host_state" "$W/img" "$W/state.bin"
    [ -n "${T64_NOPREVIEW:-}" ] || python3 "$N/preview.py" "$N" "$W/img" "$TOKENIZER" "$N/demo-prompts.jsonl" "$W/preview.md"   # every Varied text the demo can show: read it
    mac "[ ! -e ~/$T ] && mkdir -p ~/$T/obj ~/$T/img && cd ~/$BASE && cp -R inc prompts.bin ~/$T/ && cp obj/{options,exact,fast}.inc ~/$T/obj/"
    scp -q "$N"/{Makefile,*.c,*.h,*.S,*.py,*.sh} "mac.local:$T/"
    scp -q "$W/img"/{cart.bin,resident.bin,engram_rows.bin,manifest.json,n1_map.h} "mac.local:$T/img/"
    scp -q "$W/img/n1_map.h" "$W/vocab.h" "$W/state.bin" "mac.local:$T/"
    mac "cd ~/$T && export N64_INST=\$HOME/.local/share/n64-toolchain && { make demo.z64 demotest.z64 samptest.z64 expcheck.z64 soak1.z64 soak2.z64 soak3.z64 > build.log 2>&1 || { tail -30 build.log; exit 1; }; } && for p in demo demotest samptest expcheck soak1 soak2 soak3; do python3 mkrom.py \$p.z64 img \$p-rom.z64 --state state.bin >/dev/null || exit 1; done && ls -l *-rom.z64"
    echo "built: $W (references), mac.local:$T (ROMs)";;
test)
    scp -q "$N/run_console.sh" mac.local:T64-build/n1/
    mac "cd ~/$T && bash sd_states.sh ~/$T"   # before the first ROM runs: one whose states do not fit reads them from the card
    for pair in demotest:demo samptest:samp; do p=${pair%:*}
        run $p $p "$W/run-$p.log" 1300
        python3 -I - "$W/expect-${pair#*:}.txt" "$W/run-$p.log" <<'PY'
import sys
def T(p): return {(f[1], f[2]): (f[3], f[4]) for f in (l.split() for l in open(p, errors='replace')) if f[:1] == ['T'] and len(f) > 4}
E, C = T(sys.argv[1]), T(sys.argv[2]); n = sum(C.get(k) == v for k, v in E.items())
S = [l.strip().split(',') for l in open(sys.argv[2], errors='replace') if l.startswith('STATE,')]; good = sum(f[2] == '0' for f in S); runs = len({k[0] for k in C})
print(sys.argv[2].split('/')[-1], 'expected', len(E), 'exact', n, 'stored states matching', good, 'of', runs); sys.exit(not E or n < len(E) or good < runs or len(S) != good)
PY
    done
    run expcheck expcheck "$W/run-expcheck.log" 900   # experts carry no data check: read all of them
    awk '/^(BAD|PASS|S,)/; /^S,err=none,bad=0/{ok=1} END{exit !ok}' "$W/run-expcheck.log"
    touch "$W/exact"; echo "both exact, every expert read right";;
soak)                                 # optional, about an hour: every prompt with seeds 1..10 (sampled), against the host
    [ -e "$W/expect-soak.txt" ] || T64_SOAK=1 python3 "$N/gen_expect.py" "$N" "$W/img" "$W/vocab.h" "$W/expect"
    for i in 1 2 3; do run soak$i soak$i "$W/run-soak$i.log" 1500; done
    cat "$W"/run-soak[123].log > "$W/run-soak.log"
    python3 -I - "$W/expect-soak.txt" "$W/run-soak.log" <<'PY'
import sys
def T(p): return {(f[1], f[2]): (f[3], f[4]) for f in (l.split() for l in open(p, errors='replace')) if f[:1] == ['T'] and len(f) > 4}
E, C = T(sys.argv[1]), T(sys.argv[2]); n = sum(C.get(k) == v for k, v in E.items())
print('soak expected', len(E), 'exact', n, 'runs finished', len({k[0] for k in C})); sys.exit(not E or n < len(E))
PY
    ;;
card)
    [ -e "$W/exact" ] || { echo "STOP: no exact test for $name"; exit 4; }
    mac "cd ~/$T && bash sd_table.sh ~/$T/img && bash sd_states.sh ~/$T && bash sd_demo.sh ~/$T/demo-rom.z64";;
*) echo "build, test, soak or card"; exit 2;;
esac
