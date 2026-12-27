#!/bin/sh
# Run in the generated chip build directory after partition.py --prepare.
set -eu
run_cut() {
    name=$1
    read -r turn work poll <"$name-timing.txt"
    ./Vtb_chip "+GUEST=$name-active.txt" "+SERVICE=$name-service.txt" \
        +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 "+PARTITION=$2" \
        "$turn" "$work" "$poll" +LIMIT=60000000 "+DIGEST=$name.digest" \
        >"$name.log" 2>&1 || { tail -12 "$name.log"; return 1; }
    awk '/^GW_DONE,|^SDCHECK,/ { print FILENAME, $0 } /^SDTAIL_DONE,/ { ok=1 } END { exit !ok }' "$name.log"
}
for mode in shared forward; do
    run_cut "$mode-hybrid" 0
    run_cut "$mode-compact" 1
    run_cut "$mode-aligned" 2
done
