# SCO-466 exception watcher state transition.
# Input: null. Args: --argjson prev (previous state object), --argjson obs (current
# observation array), --argjson now (epoch seconds), --arg target, --argjson resolveAfter.
# Output: {state:{...}, pending:[...], resolved:[...]}.
# Pending = observed exceptions never announced. Resolved = previously announced
# exceptions absent for at least resolveAfter seconds.
($prev.exceptions // {}) as $pe
| ($obs | map({key: .fp, value: .}) | from_entries) as $cur
| ($pe | keys) as $old
| ([ $old[] | select(
       ($cur[.] == null)
       and (($pe[.].notified) // false)
       and (($now - (($pe[.].missingSinceEpoch) // $now)) >= $resolveAfter)
     ) ]) as $gone
| ($old - $gone) as $keep
| ($cur | keys) as $new
| (($keep + ($new - $keep)) | unique) as $all
| reduce $all[] as $fp ({exceptions: {}};
    .exceptions[$fp] =
      if ($cur[$fp] != null) then
        ($pe[$fp] // {}) + {
          kind: $cur[$fp].kind,
          summary: $cur[$fp].summary,
          firstSeenEpoch: (($pe[$fp].firstSeenEpoch) // $now),
          lastSeenEpoch: $now,
          occurrences: ((($pe[$fp].occurrences) // 0) + 1),
          notified: (($pe[$fp].notified) // false),
          postedCommentId: ($pe[$fp].postedCommentId // null),
          missingSinceEpoch: null
        }
      else
        $pe[$fp] + {missingSinceEpoch: (($pe[$fp].missingSinceEpoch) // $now)}
      end)
| {
    state: {
      version: 1,
      target: $target,
      postSerial: ($prev.postSerial // 0),
      lastRunEpoch: $now,
      exceptions: .exceptions
    },
    pending: ([.exceptions | to_entries[] | select((.value.notified) != true)
                | {fp: .key, kind: .value.kind, summary: .value.summary}]),
    resolved: ([$gone[] as $fp
                | {fp: $fp, kind: ($pe[$fp].kind // "unknown"),
                   summary: ($pe[$fp].summary // ""),
                   postedCommentId: ($pe[$fp].postedCommentId // null)}])
  }
