#!/bin/sh
# Run in the existing continuation-capable Vtb_chip build directory.
set -eu
run_case() {
    p=$1
    read -r turn work poll <"$p-timing.txt"
    ./Vtb_chip "+GUEST=$p-active.txt" "+SERVICE=$p-service.txt" \
        +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 +PARTITION=144 \
        +FOLLOW=0 +RETAIN_PCT=0 "$turn" "$work" "$poll" \
        +LIMIT=60000000 "+DIGEST=$p.digest" >"$p.log" 2>&1 || {
            tail -10 "$p.log"; exit 1
        }
    awk '/^GW_DONE,/ { print FILENAME,$0 } /^SDTAIL_DONE,40,/ { ok=1 } END { exit !ok }' "$p.log"
}
case "${1:-}" in
    "") group=rsp ;;
    --score) group=observed ;;
    *) echo 'expected no argument or --score' >&2; exit 2 ;;
esac
run_case "$group-tile" &
pid=$!
run_case "$group-resident"
wait "$pid"
if [ "$group" = rsp ]; then run_case rsp-half; fi
