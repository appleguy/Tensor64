#!/bin/sh
# Run from a --row-study build. Each child owns its own log and digest.
# Usage: sh rows.sh controls.txt 450 [separate same shifted]
# A failed data check is a negative outcome. Keep the log; never score
# elapsed speed for a failed arm.
set -eu
ulimit -c 0
profile=$1
pause=$2
shift 2
run() {
    placement=$1
    policy=$2
    name="row_${pause}_${placement}_${policy}"
    set -- "+PI_GAP=$pause" "+MIXED=$profile" +LIMIT=50000000 "+DIGEST=$name.digest"
    case $placement in
        separate) ;;
        same) set -- "$@" +SAMEBANK ;;
        shifted) set -- "$@" +PLUS512 ;;
        *) return 2 ;;
    esac
    case $policy in
        stock) ;;
        park) set -- "$@" +PARK ;;
        wide) set -- "$@" +GROUP32 ;;
        both) set -- "$@" +GROUP32 +PARK ;;
        *) return 2 ;;
    esac
    if ./Vtb_chip "$@" >"$name.log" 2>&1; then
        awk '/^ROW_STATS,|^SDCHECK,/{print FILENAME,$0} /^SDTAIL_DONE,/{ok=1} END{exit !ok}' "$name.log"
    else
        tail -4 "$name.log"
        return 1
    fi
}
if [ "$#" -eq 0 ]; then set -- separate same; fi
rc=0
for placement in "$@"; do
    pids=''
    for policy in ${POLICIES:-stock park wide both}; do
        run "$placement" "$policy" &
        pids="$pids $!"
    done
    for worker in $pids; do wait "$worker" || rc=1; done
done
exit "$rc"
