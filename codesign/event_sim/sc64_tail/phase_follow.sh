#!/bin/sh
# From the continuation build directory, after phase_follow.py --prepare.
set -eu
run_layout() {
    k=$1
    read -r turn work poll <"k$k-timing.txt"
    for p in $policies; do
        name=k$k-$p
        case "$p" in
            cut*) mode=2; price="+RETAIN_FILE=$name.txt" ;;
            *) mode=${p%-*}; price="+RETAIN_PCT=${p#*-}" ;;
        esac
        ./Vtb_chip "+GUEST=k$k-active.txt" "+SERVICE=k$k-service.txt" \
            +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 "+PARTITION=$k" \
            "+FOLLOW=$mode" "$price" "$turn" "$work" "$poll" \
            +LIMIT=60000000 "+DIGEST=$name.digest" >"$name.log" 2>&1 || {
                tail -10 "$name.log"; exit 1
            }
        awk '/^GW_DONE,|^SDCHECK,/ { print FILENAME,$0 } /^SDTAIL_DONE,40,/ { ok=1 } END { exit !ok }' "$name.log"
    done
}
case "${1:-}" in
    "") policies="0-0 2-100 2-50 2-0 1-50 3-50" ;;
    --split) policies="cut96 cut112 cut128" ;;
    *) echo "unknown policy group" >&2; exit 2 ;;
esac
run_layout 144 &
pid=$!
run_layout 160
wait "$pid"
