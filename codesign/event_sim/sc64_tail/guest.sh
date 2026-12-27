#!/bin/sh
# Run in the build directory with gated.txt and both.txt from profile_guest.py.
set -eu
run_guest() {
    name=$1
    profile=$2
    shift 2
    ./Vtb_chip "+GUEST=$profile.txt" +LIMIT=45000000 "+DIGEST=$name.digest" "$@" >"$name.log" 2>&1 || {
        tail -12 "$name.log"
        return 1
    }
    awk '/^GW_DONE,/{print FILENAME, $0} /^SDTAIL_DONE,/{good=1} END{exit !good}' "$name.log"
}
run_guest baseline gated
run_guest look both
run_guest serial both +SERIAL
run_guest before gated +TAIL_AT=8000000
run_guest after gated +TAIL_AT=9000000
run_guest fast gated +PI_GAP=0
run_guest slow gated +PI_GAP=650
