#!/bin/sh
# Run in the existing continuation-capable Vtb_chip build directory.
set -eu
run_case() {
    p=$1
    read -r turn work poll <"$p-timing.txt"
    ./Vtb_chip "+GUEST=$p-active.txt" "+SERVICE=$p-service.txt" \
        +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 "+PARTITION=${2:-144}" \
        +FOLLOW=0 +RETAIN_PCT=0 "$turn" "$work" "$poll" \
        +LIMIT=60000000 "+DIGEST=$p.digest" >"$p.log" 2>&1 || {
            tail -10 "$p.log"; exit 1
        }
    awk '/^GW_DONE,/ { print FILENAME,$0 } /^SDTAIL_DONE,40,/ { ok=1 } END { exit !ok }' "$p.log"
}
case "${1:-}" in
    "") group=rsp ;;
    --score) group=observed ;;
    --windows) group=windows ;;
    --transfer)
        for mode in same pooled; do
            run_case "transfer-k144-$mode" 144 &
            pid=$!
            run_case "transfer-k160-$mode" 160
            wait "$pid"
        done
        run_case transfer-k160-fixed 160
        exit 0 ;;
    --distinct)
        for mode in dat host both; do
            run_case "distinct-k144-$mode" 144 &
            pid=$!
            run_case "distinct-k160-$mode" 160
            wait "$pid"
        done
        exit 0 ;;
    *) echo 'expected no argument, --score, --windows, --transfer or --distinct' >&2; exit 2 ;;
esac
run_case "$group-tile" &
pid=$!
run_case "$group-resident"
wait "$pid"
if [ "$group" = rsp ]; then run_case rsp-half; fi
if [ "$group" = windows ]; then
    run_case windows-k144 &
    pid=$!
    run_case windows-k160 160
    wait "$pid"
fi
