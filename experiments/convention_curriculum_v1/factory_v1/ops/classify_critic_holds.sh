#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 OUTPUT_JSON HOLD_FILENAME RUN_ROOT..." >&2
  exit 2
fi
out=$1
hold_name=$2
shift 2
rows=$(mktemp "${TMPDIR:-/tmp}/t64-critic-holds.XXXXXX")
trap 'rm -f "$rows"' EXIT

for root in "$@"; do
  [[ -d "$root/units" ]] || { echo "missing units directory: $root/units" >&2; exit 1; }
  while IFS= read -r file; do
    jq -c --arg path "$file" '
      def cause($e):
        if ($e | contains("HTTP 503") and contains("Loading model")) then "model_loading_503"
        elif ($e | contains("invalid character") or contains("decode ")) then "malformed_critic_json"
        elif ($e | contains("accept contradicts rubric")) then "accept_contradicts_rubric"
        elif ($e | contains("review hash stale")) then "candidate_hash_mismatch"
        elif ($e | contains("unknown/duplicate reviewed candidate")) then "missing_or_duplicate_candidate_id"
        elif ($e | contains("rejected draft has no reason")) then "reject_missing_reason"
        elif ($e | contains("intent but no completion receipt")) then "unknown_effect_missing_receipt"
        elif ($e | contains("host is down") or contains("no route to host") or contains("connection refused") or contains("connect: operation timed out")) then "unreachable_before_completion"
        elif ($e | contains("timeout") or contains("timed out") or contains("deadline exceeded") or contains("connection reset") or contains("EOF")) then "incomplete_critic_response"
        else "unclassified"
        end;
      def retryable($c):
        ["model_loading_503","malformed_critic_json","accept_contradicts_rubric","candidate_hash_mismatch","missing_or_duplicate_candidate_id","reject_missing_reason","unreachable_before_completion","incomplete_critic_response"] | index($c) != null;
      (.error // "<missing error>") as $e |
      cause($e) as $c |
      {record_path:$path,call_directory_pattern:(($path | sub("/qa-critic-held-v4.*\\.json$"; "/calls/qa-critic-pass-v4-sabi*"))),outcome:.outcome,cause:$c,retryable:retryable($c),error:$e,candidates:(.drafts|length),candidate_ids:([.drafts[]?.candidate_id])}
    ' "$file" >> "$rows"
  done < <(find "$root/units" -type f -name "$hold_name" | sort)
done

jq -s '
  map(. + {cause_group:[.cause,.retryable]})
  | group_by(.cause_group)
  | map({cause:.[0].cause,retryable:.[0].retryable,holds:length,candidates:(map(.candidates)|add),exact_errors:(map(.error)|unique|length),sample_error:.[0].error})
  | sort_by(.cause)
  | {hold_files:(map(.holds)|add // 0),errored_candidates:(map(.candidates)|add // 0),unclassified_candidates:(map(select(.retryable==false and .cause=="unclassified")|.candidates)|add // 0),locations:{hold:"<run-root>/units/<unit>/<style>/qa-critic-held-v4*.json",call:"<run-root>/units/<unit>/<style>/calls/qa-critic-pass-v4-sabi*"},causes:.}
' "$rows" > "$out"
cat "$out"
