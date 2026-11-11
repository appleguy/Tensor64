#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
	echo "usage: $0 PRIVATE_OUT_ROOT CRITIC_OUT_ROOT..." >&2
	exit 2
fi
out=$1
shift
case "$out" in
	/Volumes/NVM/Tensor64-Private/working/*) ;;
	*) echo "output must stay under Tensor64-Private/working" >&2; exit 2 ;;
esac
if [[ -e "$out" ]]; then
	echo "refusing to overwrite $out" >&2
	exit 1
fi
mkdir -p "$out/units"
for root in "$@"; do
	while IFS= read -r -d '' receipt; do
		unit=$(basename "$(dirname "$receipt")")
		case "$unit" in
			s2-r-*|s2-s-*|s3-r-*|s3-s-*) style=neutral ;;
			s2-p-*|s3-p-*) style=ultra ;;
			*) echo "unknown shard 2/3 unit style: $unit" >&2; exit 1 ;;
		esac
		dir="$out/units/$unit/$style"
		mkdir -p "$dir"
		jq -e --arg style "$style" '
			{
				schema: "t64-shard2-critic-export-v1",
				reviewer: "local/w680-sabi-noema",
				evidence_class: "same-family",
				drafts: {
					candidates: [.candidates[] | {
						candidate_id,
						candidate_sha256,
						style: $style,
						messages: [
							{role: "user", content: .question},
							{role: "assistant", content: .answer}
						]
					}]
				},
				reviews
			}
		' "$receipt" > "$dir/qa-critic-reviewed.json"
	done < <(find "$root/units" -mindepth 2 -maxdepth 2 -type f -name receipt.json -print0 | sort -z)
done
