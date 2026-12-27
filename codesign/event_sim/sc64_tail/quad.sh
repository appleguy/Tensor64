#!/bin/sh
# Run from the simulator build after preparing each repeated AB profile.
set -eu
run_profile() {
    profile=$1
    read -r turn work poll <"$profile-timing.txt"
    for mode in pair chain; do
        name=${PREFIX:-}$profile-$mode
        set --
        if [ "$mode" = pair ]; then set -- +BARRIER; fi
        if [ "${SLOW_TRACE:-0}" = 1 ]; then set -- "$@" +SLOW_TRACE; fi
        ./Vtb_chip "+GUEST=$profile-active.txt" "+SERVICE=$profile-service.txt" \
            +LIMIT=60000000 "+DIGEST=$name.digest" "$turn" "$work" "$poll" +QUAD "$@" \
            >"$name.log" 2>&1 || {
            tail -12 "$name.log"
            return 1
        }
        awk '/^GW_DONE,/{print FILENAME, $0} /^SDTAIL_DONE,44,/{ok=1} END{exit !ok}' "$name.log"
    done
}
run_profile watch &
pid=$!
run_profile early
wait "$pid"
