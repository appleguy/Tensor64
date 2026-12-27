#!/bin/sh
# Execute from a generated, compiled Verilator build with mixed.txt.
set -eu
run_mixed() {
    name=$1
    gap=$2
    shift 2
    ./Vtb_chip +MIXED=mixed.txt +LIMIT=50000000 "+PI_GAP=$gap" "+DIGEST=$name.digest" "$@" > "$name.log" 2>&1 || {
        tail -12 "$name.log"
        return 1
    }
    awk '/^MIX_CASE,|^MIX_DENSE,/{print FILENAME, $0} /^SDTAIL_DONE,/{good=1} END{exit !good}' "$name.log"
}
for pause in 450 350 650; do
    if [ "${1:-}" = --serial-only ]; then
        run_mixed "serial_$pause" "$pause" +SERIAL
    else
        run_mixed "overlap_$pause" "$pause" &
        second=$!
        run_mixed "serial_$pause" "$pause" +SERIAL
        wait "$second"
    fi
done
