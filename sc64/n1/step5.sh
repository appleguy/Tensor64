#!/bin/bash
# step5.sh build EXPORT.npz NAME   pack the export, make the host references and the ROMs. No console use.
#                                  demotest, samptest and demo are then laid out for the caches (lay/, about 12 min; T64_LAY=0: as linked).
# step5.sh test NAME               both self-tests against the host, then every expert read at fast timing; needs the console free.
# step5.sh card NAME CARDFILE      after an exact test: put the Engram table and the demo ROM on the SD card as CARDFILE (a test name).
#                                  T64_RELEASE=1 step5.sh card NAME   releases it as "Tensor64 N1.z64"; the previous one becomes the backup.
# Runs on the Studio from repo/sc64/n1; the ROMs are built on mac.local. NAME is new for each export.
set -euo pipefail
N=$(cd "$(dirname "$0")" && pwd); I14=/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214
cmd=${1:?build, test or card}
if [ "$cmd" = test ]; then rm -f "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/step5-${2:?name}/exact"; fi   # a new test starts unproven
if [ "$cmd" = soak ]; then scp -q "$N/run_console.sh" mac.local:T64-build/n1/; fi
# Typed questions and hidden table reads are on. T64_ASK=0 builds without typed questions, T64_SDF=0 without hidden reads.
ASK=${T64_ASK:-1}; XF="-DN1_SDF=${T64_SDF:-1}"; [ "$ASK" = 0 ] || XF="-DN1_FACTS -DN1_ASK -DN1_MATCH $XF"; [ "${T64_HIRES:-0}" != 1 ] || XF="$XF -DN1_HIRES"; [ "${T64_SDL:-0}" != 1 ] || XF="$XF -DN1_SDL"
if [ "${T64_VIEWS:-0}" = 1 ]; then
    [ "${T64_HIRES:-0}" = 1 ] && [ "${T64_VIZ:-2}" = 2 ] && [ "${T64_LIGHTS:-1}" = 1 ] || {
        echo "STOP: T64_VIEWS=1 needs T64_HIRES=1; leave T64_VIZ and T64_LIGHTS unset or set them to 2 and 1"
        exit 2
    }
    T64_VIZ=2
    T64_LIGHTS=1
    XF="$XF -DN1_VIEWS"                         # L cycles plain, all four raw-memory modes and Northern Lights
fi
[ "${T64_VIZ:-0}" = 0 ] || { [ "${T64_HIRES:-0}" = 1 ] || { echo "STOP: T64_VIZ needs T64_HIRES=1"; exit 2; }; XF="$XF -DN1_VIZ=$T64_VIZ -DN1_VIZ_MIRROR=${T64_VIZ_MIRROR:-1}"; }   # live displays under the reply; 2: long exposure and lamps; 3: lanes of the CPU, the RSP and the cartridge; 4: the memory rows as discs, T64_VIZ_MIRROR=0 without the mirroring
[ "${T64_LIGHTS:-0}" = 0 ] || { [ "${T64_HIRES:-0}" = 1 ] && { [ "${T64_VIZ:-0}" = 0 ] || [ "${T64_VIEWS:-0}" = 1 ]; } || { echo "STOP: T64_LIGHTS needs T64_HIRES=1 and no T64_VIZ unless T64_VIEWS=1"; exit 2; }; XF="$XF -DN1_LIGHTS=$T64_LIGHTS"; }   # northern lights under the reply; 2: also full screen while the question is read
[ "${T64_TAIL:-0}" = 0 ] || XF="$XF -DN1_QUIET=2"   # T64_TAIL=1: prompt pieces before the last skip the scores nobody reads
SP=/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/specialists/speed/match-20261222   # search model and its Python
ASKIN=$I14/sc64/ask-inputs   # lines.txt (searched lines; the first 49 get a stored card, the first 3 are the built-in questions' facts), wordings.jsonl
if [ "$cmd" = build ]; then export_npz=${2:?export}; name=${3:?name}; else name=${2:?name}; fi
case $name in *[!A-Za-z0-9._-]*) echo "STOP: build name may contain letters, digits, dots, underscores and hyphens" >&2; exit 2;; esac
W=$I14/sc64/step5-$name; T=T64-build/n1-step5-$name; BASE=T64-build/n1-p14   # BASE: generated files the program needs (fatfs, options, prompts.bin)
MAC_POOL=/Volumes/NVM/T64-build
MAC_BUILD=/Volumes/NVM/$T
LAY_TRACE=${T64_LAY_TRACE:-T64-build/n1-lay-trace}   # on mac.local: the stored cache trace the layout step orders from (lay/README.md)
TOKENIZER=/Volumes/sNVM/workspaces/Tensor64/research/custom-model-from-scratch-20261209/pebble-2k-tokenizer.json
mac() { ssh -o ServerAliveInterval=30 mac.local "bash -c '$1'"; }
mac_pool_ready() { mac "df -P /Volumes/NVM | tail -1 | rg -q \" /Volumes/NVM\$\""; }
share_engram_table() {
    local source=$W/img/engram_rows.bin cache=$MAC_POOL/engram-tables digest table staged
    digest=$(zhash "$source" | awk '{print $1}')
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || return 1
    table=$cache/$digest.bin
    staged=$cache/$digest.$name.upload
    (
        flock -x 9
        mac "mkdir -p $cache"
        if ! mac "[ -s $table ]"; then
            scp -q "$source" "mac.local:$staged"
            mac "actual=\$(zhash $staged) && [ \"\${actual%% *}\" = $digest ] && chmod a-w $staged && mv -n $staged $table"
        fi
        mac "ln -s $table $MAC_BUILD/img/engram_rows.bin"
    ) 9>"$I14/sc64/.step5-engram.lock"
}
run() { # ROM RUN LOG DEADLINE
    local d=run-$2-$(date +%m%d-%H%M%S) last
    mac "cd ~/T64-build/n1 && T64_GUEST_DEADLINE=$4 bash run_console.sh ~/$T/$1-rom.z64 ~/$T/$d"
    last=$(mac "ls -dt ~/$T/$d ~/$T/$d-r? 2>/dev/null | head -1"); [ -n "$last" ] || { echo "STOP: no run folder for $2"; exit 6; }
    rm -f "$3"; scp -q "mac.local:$last/guest_usb.log" "$3"; }
pack_image() {
    local dir=$1
    if [ "${T64_ROWS8:-}" = 1 ]; then
        python3 "$N/../image/pack_n1.py" "$export_npz" "$dir/img16"
        python3 "$N/../image/rows8.py" "$dir/img16" "$dir/img"
    else
        python3 "$N/../image/pack_n1.py" "$export_npz" "$dir/img"
    fi
}
clear_pack_scratch() {
    rm -rf /Volumes/Optane/scratch/tensor64-console/img16 /Volumes/Optane/scratch/tensor64-console/img
}
pack_build_image() {
    local scratch=/Volumes/Optane/scratch/tensor64-console
    if df -Pk /Volumes/Optane 2>/dev/null | awk '$6 == "/Volumes/Optane" && $4 >= 26214400 { ready = 1 } END { exit !ready }' &&
        command -v flock >/dev/null && mkdir -p "$scratch"; then
        (
            flock -x 9
            trap clear_pack_scratch EXIT
            clear_pack_scratch
            echo "Packing image in $scratch"
            pack_image "$scratch"
            # Host references and later soaks read the finished image in their own build directory.
            mv "$scratch/img" "$W/img"
        ) 9>"$scratch/.pack.lock"
    else
        echo "Optane scratch unavailable or below 25 GiB free; packing in $W" >&2
        pack_image "$W"
    fi
}
gen_expect() {   # host references; a typed-question build answers the three built-in questions with their facts
    if [ "$(cat "$1/ask" 2>/dev/null)" = 1 ]; then ASKED=1 FACTS="$1/facts3.tsv" python3 "$N/gen_expect.py" "$N" "$1/img" "$1/vocab.h" "$1/expect"
    else python3 "$N/gen_expect.py" "$N" "$1/img" "$1/vocab.h" "$1/expect"; fi; }
card_files() {   # the console must be free: sd_ask.sh switches it off to write
    if [ "$(cat "$W/ask" 2>/dev/null)" = 1 ]; then mac "cd ~/$T && T64_RELEASE=${T64_RELEASE:-0} bash sd_ask.sh ~/$T"; fi; }
case $cmd in
build)
    [ ! -e "$W" ] || { echo "STOP: $W exists"; exit 2; }
    mac_pool_ready || { echo "STOP: /Volumes/NVM is not mounted on mac.local" >&2; exit 2; }
    for s in "$export_npz.sha256" "${export_npz%.npz}.sha256"; do
        if [ -f "$s" ]; then [ "$(awk '{print $1; exit}' "$s")" = "$(zhash "$export_npz" | awk '{print $1}')" ] || { echo "STOP: $s does not match the export"; exit 3; }; echo "sidecar matches"; fi
    done
    python3 -I -B "$N/check_export.py" "$export_npz" --expect "${T64_EXPECT:-6eff533406b92096}" || { echo "STOP: export check failed; the card keeps what it has"; exit 5; }
    # a next-model export (its own T64_EXPECT) is built with 8-bit rows, 34 bytes each; T64_ROWS8=0 asks for 16-bit ones on purpose
    next=0; [ "${T64_EXPECT:-6eff533406b92096}" = 6eff533406b92096 ] || [ "${T64_ROWS8:-}" = 0 ] || next=1
    [ "$next" = 0 ] || [ "${T64_ROWS8:-}" = 1 ] || { echo "STOP: a next-model export needs T64_ROWS8=1"; exit 7; }
    [ "${T64_LAY:-1}" = 0 ] || mac "[ -s ~/$LAY_TRACE/trace.bin ]" || { echo "STOP: no cache trace in mac.local:$LAY_TRACE (lay/README.md makes one), or build with T64_LAY=0"; exit 8; }
    mkdir -p "$W"
    [ "${T64_ROWS8:-}" = 1 ] && echo "table rows: 8-bit" || echo "table rows: 16-BIT (a next-model card needs T64_ROWS8=1)"
    pack_build_image
    python3 "$N/gen_map.py" "$W/img" "$W/img/n1_map.h"
    [ "$next" = 0 ] || rg -qx "#define N1_ROW_BYTES ${T64_ROW_BYTES:-34}" "$W/img/n1_map.h" || { echo "STOP: the map does not say ${T64_ROW_BYTES:-34} bytes per table row"; exit 7; }
    python3 "$N/gen_vocab.py" "$TOKENIZER" "$N/demo-prompts.jsonl" "$W/vocab.h"
    if [ "$ASK" != 0 ]; then   # tokenizer tables for typing, and the six card files (stored cards and search index), made anew with the weights
        PY="$SP/.venv/bin/python"; BL="$SP/ref/blink-8M"; mkdir -p "$W/card"
        python3 -I "$N/gen_tok.py" --bpe "$TOKENIZER" --wp "$BL/tokenizer.json" --out "$W"
        head -49 "$ASKIN/lines.txt" > "$W/cards.txt"; head -3 "$ASKIN/lines.txt" > "$W/facts3.txt"
        for f in cards facts3; do "$PY" -B "$N/make_facts.py" "$TOKENIZER" "$W/$f.txt" "$W/$f.tsv"; done
        cc -O2 -ffp-contract=off -I "$N" -I "$W/img" -I "$W" "$N/host_facts.c" -lm -o "$W/host_facts"
        "$W/host_facts" "$W/img" "$W/cards.tsv" "$W/card"
        "$PY" -B "$N/make_match.py" --facts "$ASKIN/lines.txt" --wordings "$ASKIN/wordings.jsonl" --model "$BL" --out "$W/card" --threshold 0.43 --image "$(sed -n 's/^#define N1_IMAGE "\(.*\)"$/\1/p' "$W/img/n1_map.h")"
    fi
    printf '%s\n' "$ASK" > "$W/ask"
    gen_expect "$W"
    # the state after each built-in prompt, stored in the ROM so the first word comes at once; made anew with every build (weights, prompts, layout)
    cc -O3 -std=gnu11 -ffp-contract=off -I "$N" -I "$W/img" -I "$W" "$N/host_state.c" -lm -o "$W/host_state"
    "$W/host_state" "$W/img" "$W/state.bin"
    [ -n "${T64_NOPREVIEW:-}" ] || python3 "$N/preview.py" "$N" "$W/img" "$TOKENIZER" "$N/demo-prompts.jsonl" "$W/preview.md"   # every Varied text the demo can show: read it
    mac_pool_ready && mac "[ ! -e ~/$T ] && [ ! -L ~/$T ] && mkdir -p $MAC_POOL && mkdir $MAC_BUILD && mkdir $MAC_BUILD/obj $MAC_BUILD/img && ln -s $MAC_BUILD ~/$T && cd ~/$BASE && cp -R inc prompts.bin $MAC_BUILD/ && cp obj/{options,exact,fast}.inc $MAC_BUILD/obj/"
    scp -q "$N"/{Makefile,*.c,*.h,*.S,*.py,*.sh} "mac.local:$T/"
    R="$N/../../Markdown-Renderer/console"; xxd -i < "$R/terminal.i4" > "$W/t64_font.inc"; scp -q "$R/t64_cells.h" "$W/t64_font.inc" "mac.local:$T/"   # for T64_HIRES=1
    [ "${T64_HIRES:-0}" != 1 ] || [ ! -d "$W/card" ] || cp "$R/body.i4" "$R/pixel.i4" "$W/card/"   # the faces the menu can change to
    scp -q "$W/img"/{cart.bin,resident.bin,manifest.json,n1_map.h} "mac.local:$T/img/"
    share_engram_table
    scp -q "$W/img/n1_map.h" "$W/vocab.h" "$W/state.bin" "mac.local:$T/"
    TK=""; if [ "$ASK" != 0 ]; then scp -q "$W/n1_bpe.bin" "$W/n1_wp.bin" "mac.local:$T/"; scp -qr "$W/card" "mac.local:$T/"; TK="--tok ."; fi
    [ "${T64_CARD_STATES:-0}" != 1 ] || TK="$TK --card-states"   # prompt states stay on the card, off the cartridge (mkrom.py)
    [ "${T64_AHEAD:-0}" != 1 ] || [ "$ASK" = 0 ] || XF="$XF -DN1_AHEAD"    # T64_AHEAD=1: a typed question is read while it is typed
    mac "cd ~/$T && export N64_INST=\$HOME/.local/share/n64-toolchain && { make demo.z64 demotest.z64 samptest.z64 expcheck.z64 soak1.z64 soak2.z64 soak3.z64 N64_CFLAGS_X=\"$XF\" > build.log 2>&1 || { tail -30 build.log; exit 1; }; } && for p in demo demotest samptest expcheck soak1 soak2 soak3; do python3 mkrom.py \$p.z64 img \$p-rom.z64 --state state.bin $TK >/dev/null || exit 1; done && ls -l *-rom.z64"
    # Cache layout: order code and static buffers from a stored cache trace and relink. The object files are the same ones and only addresses
    # move; the ROMs written here are the ones `test` compares with the host word for word, and `card` takes only a tested demo ROM.
    if [ "${T64_LAY:-1}" != 0 ]; then
        scp -qr "$N/lay" "mac.local:$T/"
        mac "cd ~/$T && { MKROM_ARGS=\"--state state.bin $TK\" bash lay/lay.sh ~/$LAY_TRACE . $MAC_BUILD-lay ${T64_LAY_SECONDS:-600} demotest samptest demo > lay.log 2>&1 || { tail -20 lay.log; echo STOP: layout failed, the ROMs are as linked; exit 1; }; } && ln -s $MAC_BUILD-lay ~/$T-lay && for p in demotest samptest demo; do mv \$p-rom.z64 \$p-rom-unlaid.z64 && cp -c $MAC_BUILD-lay/\$p-rom.z64 \$p-rom.z64 || exit 1; done && awk \"/^==|as linked|best:|not where|unchanged/\" lay.log"
    fi
    echo "built: $W (references), mac.local:$T (ROMs)";;
test)
    scp -q "$N/run_console.sh" mac.local:T64-build/n1/
    scp -q "$N"/{sd_demo,sd_ask,sd_states,sd_table}.sh "mac.local:$T/"
    # before the first ROM runs: it opens the table on the card, and one whose states do not fit reads those from the card too
    mac "cd ~/$T && bash sd_table.sh ~/$T/img && T64_RELEASE=${T64_RELEASE:-0} bash sd_states.sh ~/$T"
    card_files
    for pair in demotest:demo samptest:samp; do p=${pair%:*}
        run $p $p "$W/run-$p.log" 1300
        python3 -I - "$W/expect-${pair#*:}.txt" "$W/run-$p.log" <<'PY'
import sys
def lines(p): return [((f[1], f[2]), (f[3], f[4])) for f in (l.split() for l in open(p, errors='replace')) if f[:1] == ['T'] and len(f) > 4]
E = dict(lines(sys.argv[1])); L = lines(sys.argv[2]); C = dict(L); n = sum(C.get(k) == v for k, v in E.items()); last = {}
for r, p in E: last[r] = max(int(p), last.get(r, 0))
over = sum(int(p) > last.get(r, -1) for (r, p), _ in L); dup = len(L) - len(C)   # a run or a token the host does not have (places before its first are the prompt)
end = [l.strip() for l in open(sys.argv[2], errors='replace') if l.startswith('S,')]
S = [l.strip().split(',') for l in open(sys.argv[2], errors='replace') if l.startswith('STATE,')]; good = sum(f[2] == '0' for f in S); runs = len({k[0] for k in C}) - len({l.split()[1] for l in open(sys.argv[1]) if l.startswith('NF ')})   # runs after a card have no stored state
print(sys.argv[2].split('/')[-1], 'expected', len(E), 'exact', n, 'stored states matching', good, 'of', runs, 'extra', over, 'repeated', dup, 'end', end)
sys.exit(not E or n < len(E) or over or dup or end != ['S,err=none'] or good != runs or len(S) != good)
PY
    done
    run expcheck expcheck "$W/run-expcheck.log" 900   # experts carry no data check: read all of them
    awk '/^(BAD|PASS|S,)/; /^PASS [0-9]+ [a-z]+ experts=1280 bad=0/{n++} /^S,err=none,bad=0/{ok=1} END{if (n != 6) print "expcheck: " n+0 " of 6 passes read every expert"; exit !(ok && n == 6)}' "$W/run-expcheck.log"
    touch "$W/exact"; echo "both exact, every expert read right";;
soak)                                 # optional, about an hour: every prompt with seeds 1..10 (sampled), against the host
    [ -e "$W/expect-soak.txt" ] || T64_SOAK=1 gen_expect "$W"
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
    cardfile=${3:-}; [ -n "$cardfile" ] || { [ "${T64_RELEASE:-}" = 1 ] || { echo "STOP: give a test file name, or set T64_RELEASE=1 to release"; exit 7; }; cardfile="Tensor64 N1.z64"; }
    scp -q "$N"/{sd_demo,sd_ask,sd_states,sd_table}.sh "mac.local:$T/"   # a tree built earlier has older card scripts
    mac "cd ~/$T && bash sd_table.sh ~/$T/img && T64_RELEASE=${T64_RELEASE:-0} bash sd_states.sh ~/$T"; card_files
    mac "cd ~/$T && T64_RELEASE=${T64_RELEASE:-0} bash sd_demo.sh ~/$T/demo-rom.z64 \"$cardfile\"";;
*) echo "build, test, soak or card"; exit 2;;
esac
