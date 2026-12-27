#!/bin/sh
# Run in the chip build folder after publication.py ... --bridge ... --prepare.
set -eu
run_pair() {
    profile=$1
    read -r turn work poll <"$profile-timing.txt"
    for arm in within bridge; do
        name=$profile-$arm
        set --
        if [ "$arm" = bridge ]; then set -- +BRIDGE; fi
        ./Vtb_chip "+GUEST=$profile-active.txt" "+SERVICE=$profile-service.txt" \
            +LIMIT=45000000 "+DIGEST=$name.digest" "$turn" "$work" "$poll" "$@" >"$name.log" 2>&1 || {
            tail -12 "$name.log"
            return 1
        }
        awk '/^GW_DONE,/{print FILENAME, $0} /^SDTAIL_DONE,/{ok=1} END{exit !ok}' "$name.log"
    done
}
run_pair watch &
watch_pid=$!
run_pair early
wait "$watch_pid"
