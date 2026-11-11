#!/bin/bash
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

write_case() {
	local unit=$1 error=$2
	mkdir -p "$tmp/units/$unit"
	jq -n --arg error "$error" '{error:$error}' > "$tmp/units/$unit/held.json"
}

write_case refused 'dial tcp: connect: connection refused'
write_case host-down 'dial tcp: connect: host is down'
write_case reset 'local HTTP non-retryable: read tcp: read: connection reset by peer'
write_case connect-timeout 'dial tcp: connect: operation timed out'
write_case read-timeout 'read tcp 10.0.0.1: read: operation timed out'
write_case invalid 'invalid review: bad verdict'
write_case unknown 'local HTTP non-retryable: connection reset'

actual=$("$script_dir/classify-shard2-critic-errors.sh" "$tmp")
for expected in \
	$'refused\tconnection_refused\tyes' \
	$'host-down\thost_unreachable\tyes' \
	$'reset\tconnection_reset\tyes' \
	$'connect-timeout\tconnect_timeout\tyes' \
	$'read-timeout\tread_timeout\tyes' \
	$'invalid\treview_validation\tyes' \
	$'unknown\tunknown_effect_http_failure\tno'; do
	grep -Fq "$expected" <<<"$actual" || { echo "missing classification: $expected" >&2; exit 1; }
done

echo 'shard2 critic error classification: ok'
