#!/bin/sh
# Run from the generated bench directory after continuation.py --prepare.
set -eu
case "${1:-}" in
  "") first=watch; second=early; full= ;;
  --full-chain) first=serial; second=tile; full=+FULL_PROFILE ;;
  *) echo "usage: sh follow.sh [--full-chain]" >&2; exit 2 ;;
esac
run_one() {
  profile=$1
  mode=$2
  retain=$3
  read -r turn work poll <"$profile-timing.txt"
  name=$profile-$mode-$retain
  if [ "$retain" = split ]; then arg="+RETAIN_FILE=$profile-retained.txt"; else arg="+RETAIN_PCT=$retain"; fi
  ./Vtb_chip "+GUEST=$profile-active.txt" "+SERVICE=$profile-service.txt" \
    +LIMIT=60000000 "+DIGEST=$name.digest" "$turn" "$work" "$poll" +QUAD \
    $full "+FOLLOW=$mode" "$arg" >"$name.log" 2>&1 || { tail -14 "$name.log"; return 1; }
  awk '/^GW_DONE,|^SDCHECK,/{print FILENAME,$0} /^SDTAIL_DONE,44,/{ok=1} END{exit !ok}' "$name.log"
}
./Vtb_chip +FOLLOW=4 +FOLLOW_TEST +FOLLOW_TIMEOUT +LIMIT=60000000 >directed.log 2>&1 || {
  tail -15 directed.log
  exit 1
}
run_profile() {
    for mode in 0 1 2 3; do
        run_one "$1" "$mode" 0
        if [ "$mode" != 0 ]; then
            run_one "$1" "$mode" 50
            run_one "$1" "$mode" 100
        fi
        if [ "$mode" = 2 ]; then run_one "$1" 2 split; fi
    done
}
run_profile "$first" &
pid=$!
run_profile "$second"
wait "$pid"
