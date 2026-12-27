#!/bin/sh
# Run from the chip directory after phase_chain.py --prepare.
set -eu
mode=shift
if [ "${1:-}" = "--direct" ]; then mode=direct; fi
for k in 144 160 176 204; do
    name=$mode$k
    read -r turn work poll <"$name-timing.txt"
    ./Vtb_chip "+GUEST=$name-active.txt" "+SERVICE=$name-service.txt" \
        +QUAD +FULL_PROFILE +SLOW_TRACE +PI_GAP=450 "+PARTITION=$k" \
        "$turn" "$work" "$poll" +LIMIT=60000000 "+DIGEST=$name.digest" \
        >"$name.log" 2>&1 || { tail -12 "$name.log"; exit 1; }
    awk '/^GW_DONE,|^SDCHECK,/ { print FILENAME, $0 } /^SDTAIL_DONE,40,/ { ok=1 } END { exit !ok }' "$name.log"
done
