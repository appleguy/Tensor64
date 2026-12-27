#!/bin/sh
# Run inside Vtb_chip's build directory. Each run gets a fresh model and log.
set -eu
run_tail() {
    name=$1
    shift
    ./Vtb_chip +SDTAIL +LIMIT=45000000 "+DIGEST=$name.digest" "$@" >"$name.log" 2>&1 || {
        tail -12 "$name.log"
        return 1
    }
    awk '/^SDTAIL_DONE,/{print FILENAME, $0; good=1} END{exit !good}' "$name.log"
}
for busy in 0 40 56 80 160 256 320 400; do
    run_tail "busy-$busy" "+CARD_BUSY=$busy"
done
for ncr in 3 4 5 6 7 9; do
    run_tail "ncr-$ncr" +CARD_BUSY=40 "+CARD_NCR=$ncr"
done
for gap in 0 450 650; do
    run_tail "hybrid-$gap" +HYBRID +CARD_BUSY=40 "+PI_GAP=$gap"
done
run_tail "hybrid-ncr5" +HYBRID +CARD_BUSY=40 +CARD_NCR=5
# Defaults derived by calibrate.py from the four 11-job scan traces.
run_tail "calibrated" +PAIR +CARD_BUSY=40 "+CARD_LAT=${SD_LAT:-17508}" "+CARD_NCR=${SD_NCR:-5}"
