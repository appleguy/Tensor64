#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
	echo "usage: $0 QA_PILOT_ROOT" >&2
	exit 2
fi
pilot=$1

sum_jq() {
	local filter=$1
	shift
	find "$@" -name receipt.json -print0 | xargs -0 jq -r "$filter" | awk '{ n += $1 } END { printf "%.0f\n", n }'
}

s1_nanos=$(sum_jq 'select(.model == "local/w680-sabi-noema") | (.wall_nanos // 0)' \
	"$pilot/shard1-w1/run/units" "$pilot/shard1-w2/run/units" \
	"$pilot/shard1-w3/run/units" "$pilot/shard1-w4/run/units")
s2_v2_nanos=$(find "$pilot/shard2-run-v2/units" -name receipt.json -print0 | \
	xargs -0 jq -r 'select((.unit_id | startswith("s2-r-")) and .result.model == "local/w680-sabi-noema") | (.result.wall_nanos // 0)' | \
	awk '{ n += $1 } END { printf "%.0f\n", n }')
s2_v3_nanos=$(find "$pilot/shard2-run-v3/units" -name receipt.json -print0 | \
	xargs -0 jq -r 'select((.unit_id | startswith("s2-")) and .result.model == "local/w680-sabi-noema") | (.result.wall_nanos // 0)' | \
	awk '{ n += $1 } END { printf "%.0f\n", n }')
s2_critic_nanos=$(sum_jq 'select(.result.model == "local/w680-sabi-noema") | (.result.wall_nanos // 0)' \
	"$pilot/shard2-critic-v1/out/units")
s1_kept=$(jq -r '.kept' "$pilot/filter-v3/summary.json")
s2_kept=$(jq -r '.kept' "$pilot/filter-s2-v1/summary.json")

awk -v s1n="$s1_nanos" -v s2n="$((s2_v2_nanos + s2_v3_nanos + s2_critic_nanos))" \
	-v s1k="$s1_kept" -v s2k="$s2_kept" 'BEGIN {
		const = 3600000000000
		h1 = s1n / const
		h2 = s2n / const
		rate1 = s1k / h1
		rate2 = s2k / h2
		rate = (s1k + s2k) / (h1 + h2)
		printf "shard1_kept=%d shard1_sabi_hours=%.3f shard1_kept_per_hour=%.3f\n", s1k, h1, rate1
		printf "shard2_kept=%d shard2_sabi_hours=%.3f shard2_kept_per_hour=%.3f\n", s2k, h2, rate2
		printf "observed_kept=%d observed_sabi_hours=%.3f observed_kept_per_hour=%.3f\n", s1k+s2k, h1+h2, rate
		printf "1M_total_hours=%.1f 1M_additional_from_250k_hours=%.1f\n", 1000000/rate, 750000/rate
		printf "2M_total_hours=%.1f 2M_additional_from_250k_hours=%.1f\n", 2000000/rate, 1750000/rate
	}'
