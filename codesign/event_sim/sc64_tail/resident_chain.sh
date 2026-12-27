#!/bin/sh
# Run in the existing continuation-capable Vtb_chip build directory.
set -eu
run_case() {
    p=rsp-$1
    read -r turn work poll <"$p-timing.txt"
    ./Vtb_chip "+GUEST=$p-active.txt" "+SERVICE=$p-service.txt" \
        +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 +PARTITION=144 \
        +FOLLOW=0 +RETAIN_PCT=0 "$turn" "$work" "$poll" \
        +LIMIT=60000000 "+DIGEST=$p.digest" >"$p.log" 2>&1 || {
            tail -10 "$p.log"; exit 1
        }
    awk '/^GW_DONE,/ { print FILENAME,$0 } /^SDTAIL_DONE,40,/ { ok=1 } END { exit !ok }' "$p.log"
}
run_case tile &
pid=$!
run_case resident
wait "$pid"
run_case half
