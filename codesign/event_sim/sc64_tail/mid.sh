#!/bin/sh
# Run in the chip build folder after publication.py ... --mid ... --prepare.
set -eu
run_series() {
    profile=$1
    read -r turn work poll <"$profile-timing.txt"
    for tile in 0 6 1 3 9 12 18; do
        name=$profile-tile$tile
        ./Vtb_chip "+GUEST=$profile-active.txt" "+SERVICE=$profile-service.txt" \
            +LIMIT=45000000 "+DIGEST=$name.digest" "$turn" "$work" "$poll" \
            +BRIDGE "+MID_TILE=$tile" >"$name.log" 2>&1 || {
            tail -12 "$name.log"
            return 1
        }
        awk '/^GW_DONE,/{print FILENAME, $0} /^SDTAIL_DONE,/{ok=1} END{exit !ok}' "$name.log"
    done
}
run_series fresh &
fresh_pid=$!
run_series prior
wait "$fresh_pid"
