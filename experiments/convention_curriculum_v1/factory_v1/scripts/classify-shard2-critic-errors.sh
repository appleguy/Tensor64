#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
	echo "usage: $0 CRITIC_OUT_ROOT" >&2
	exit 2
fi
root=$1
printf 'unit\tcause\tretryable\terror\n'
while IFS= read -r -d '' path; do
	unit=$(basename "$(dirname "$path")")
	error=$(jq -r '.error // "unknown"' "$path")
	case "$error" in
		*"connection refused"*) cause=connection_refused; retryable=yes ;;
		*"host is down"*) cause=host_unreachable; retryable=yes ;;
		*"connection reset by peer"*) cause=connection_reset; retryable=yes ;;
		*"operation timed out"*)
			if [[ "$error" == *"read tcp"* ]]; then cause=read_timeout; else cause=connect_timeout; fi
			retryable=yes
			;;
		*"invalid review"*|*"candidate has no review"*) cause=review_validation; retryable=yes ;;
		*"local HTTP non-retryable"*) cause=unknown_effect_http_failure; retryable=no ;;
		*) cause=other; retryable=no ;;
	esac
	printf '%s\t%s\t%s\t%s\n' "$unit" "$cause" "$retryable" "$error"
done < <(find "$root/units" -type f \( -name held.json -o -name invalid.json \) -print0 | sort -z)
