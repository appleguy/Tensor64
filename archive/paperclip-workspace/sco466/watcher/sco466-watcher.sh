#!/bin/sh
# SCO-466 exception-only observer for the SCO-337 native-runner lane.
# Read-only: it never restarts, redeploys, steers, repairs or claims work.
# Emits one deduplicated advisory notice to SCO-435 (no assignee => no wake) only
# on a state change, and one resolution notice when a reported exception clears.
# Zero inference: POSIX sh + jq + read-only Paperclip CLI/provider GETs.
set -u
umask 077
PATH=${SCO466_PATH:-/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin}
export PATH

DIR=$(cd "$(dirname "$0")" && pwd -P)
SELF=$DIR/sco466-watcher.sh
ROOT=${SCO466_ROOT:-/Volumes/NVM/Paperclip}
PC=${SCO466_PC:-$ROOT/bin/pc}
PCC=${SCO466_PCC:-$ROOT/bin/pcc}
TMP=${SCO466_TMP:-/Volumes/NVM/AI_Agent_Runtime/tmp}
ACCEPT=${SCO466_ACCEPT:-$ROOT/ops/research/runner-control/experiments/unified-native-mission}
BACKENDS=${SCO466_BACKENDS:-$ROOT/backends}
CLI_CURRENT=${SCO466_CLI_CURRENT:-$ROOT/cli/current}
STATE=${SCO466_STATE:-$DIR/../runtime/state.json}
SEEN=${SCO466_SEEN:-$DIR/../runtime/unbound-seen.json}
LOG=${SCO466_LOG:-$DIR/../runtime/watcher.log}
LOCK=${SCO466_LOCK:-$DIR/../runtime/watcher.lock}
TARGET=${SCO466_TARGET:-SCO-435}
COMPANY=${SCO466_COMPANY:-55cef09f-ec08-4e71-8e7f-2afb4a912ce8}
SESSION=${SCO466_SESSION:-sco466-watcher}
DRY=${SCO466_DRY_RUN:-0}
HOME=${SCO466_HOME:-${HOME:-/Users/tech}}

STALL_SECONDS=${SCO466_STALL_SECONDS:-1800}
IDLE_SECONDS=${SCO466_IDLE_SECONDS:-900}
DEPLOY_STALE_SECONDS=${SCO466_DEPLOY_STALE_SECONDS:-900}
DRIFT_SECONDS=${SCO466_DRIFT_SECONDS:-1800}
UNBOUND_SECONDS=${SCO466_UNBOUND_SECONDS:-180}

NOW=${SCO466_NOW:-$(date +%s)}
RESOLVE_AFTER=${SCO466_RESOLVE_AFTER:-900}
case "$NOW" in ''|*[!0-9]*) echo "sco466-watcher: bad SCO466_NOW" >&2; exit 2;; esac
NOWISO=$(date -u -r "$NOW" '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null) ||
  NOWISO=$(date -u -d "@$NOW" '+%Y-%m-%dT%H:%M:%SZ')
mkdir -p "$(dirname "$STATE")" "$(dirname "$LOG")" "$(dirname "$SEEN")" || exit 2

for prog in jq curl flock; do
  command -v "$prog" >/dev/null 2>&1 || { echo "sco466-watcher: missing $prog" >&2; exit 2; }
done
[ -x "$PC" ] || { echo "sco466-watcher: missing $PC" >&2; exit 2; }

# One run at a time; a still-running prior run skips this tick.
exec 9>"$LOCK" || exit 2
flock -n 9 || exit 0

# Every run writes exactly one receipt line to $LOG and to stdout, so a launchd
# StandardOutPath is never the only record of an observation.
emit() { printf '%s\n' "$1" >>"$LOG"; printf '%s\n' "$1"; }
nowiso_of() { date -u -r "$1" '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null ||
  date -u -d "@$1" '+%Y-%m-%dT%H:%M:%SZ'; }
mtime() { stat -f '%m' "$1" 2>/dev/null || stat -c '%Y' "$1" 2>/dev/null; }
# Credentials never enter argv, stdout, logs or this repository.
pc() { env -i PATH="$PATH" HOME="$HOME" "$PC" "$@" --json 2>/dev/null; }

acceptance_obs() {
  base=$ACCEPT/acceptance-evidence
  [ -d "$base" ] || return 0
  tag=$(ls -1 "$base" 2>/dev/null | LC_ALL=C grep '^ACCEPT-' | LC_ALL=C sort | tail -1)
  [ -n "$tag" ] || return 0
  tsv=$base/$tag/cases.tsv
  [ -s "$tsv" ] || return 0
  [ -z "${SCO466_ACCEPT_TAG:-}" ] || tag=$SCO466_ACCEPT_TAG
  tsv=$base/$tag/cases.tsv
  [ -s "$tsv" ] || return 0
  while IFS='|' read -r idx route agent run issue; do
    case "$idx" in ''|*[!0-9]*) continue;; esac
    case "$issue" in ''|*[!A-Za-z0-9_-]*) continue;; esac
    meta=$(pc issue get "$issue" 2>/dev/null) || continue
    status=$(printf '%s' "$meta" | jq -r '.status // "unknown"')
    case "$status" in done|cancelled) continue;; esac
    upd=$(printf '%s' "$meta" | jq -r '.updatedAt // empty')
    cmax=$(pc issue comments "$issue" 2>/dev/null |
      jq -r '[.[]? | select((.deletedAt // null) == null) | .createdAt // empty]
             | map(select(. != "")) | max // empty')
    rmax_live=$(pc issue runs "$issue" 2>/dev/null | jq -r '
      [.[]? | ((.startedAt // .createdAt // ""), (.finishedAt // ""),
               (.lastUsefulActionAt // "")) | select(. != "")]
      | max // empty')
    live=$(pc issue runs "$issue" 2>/dev/null |
      jq -r '[.[]? | select(.status == "running")] | length')
    [ "$live" -gt 0 ] 2>/dev/null && continue
    last=$(jq -nr --arg u "$upd" --arg c "$cmax" --arg r "$rmax_live" '
      def ep: sub("\\.[0-9]+Z$"; "Z") | fromdateiso8601 | floor;
      [$u, $c, $r] | map(select(. != "")) | map(ep) | max // empty')
    [ -n "$last" ] || continue
    age=$((NOW - last))
    [ "$age" -gt "$STALL_SECONDS" ] || continue
    jq -nc --arg fp "accept-stall:$issue:$last:$idx" --arg issue "$issue" \
      --arg tag "$tag" --arg route "$route" --arg run "$run" --arg idx "$idx" \
      --arg at "$(nowiso_of "$last")" --argjson age "$age" '
      {fp: $fp, kind: "acceptance-stall",
       summary: ("acceptance case " + $idx + " (" + $route + ") issue " + $issue +
         " has no material transition for " + (($age / 60) | floor | tostring) +
         " min (last " + $at + "); case run " + ($run[0:8]) +
         "; evidence acceptance-evidence/" + $tag + "/cases.tsv row " + $idx)}'
  done <"$tsv"
}

deploy_obs() {
  man=$(ls -1t "$TMP"/pc-deploy-drain-*.json 2>/dev/null | head -1)
  running=0
  pgrep -f '[d]eploy-drain\.mjs' >/dev/null 2>&1 && running=1
  pgrep -f '[b]in/pc-deploy' >/dev/null 2>&1 && running=1
  [ "${SCO466_DEPLOY_RUNNING:-0}" = 1 ] && running=1
  if [ -n "$man" ] && [ -r "$man" ]; then
    phase=$(jq -r '.phase // "unknown"' "$man" 2>/dev/null)
    fin=$(jq -r 'if .finishedAt == null then "null" else "set" end' "$man" 2>/dev/null)
    started=$(jq -r '.startedAt // empty' "$man" 2>/dev/null)
    pid=$(jq -r '.serverPid // empty' "$man" 2>/dev/null)
    age=$((NOW - $(mtime "$man")))
    case "$phase" in
      draining|quiescent|paused-for-restart|released)
        if [ "$fin" = null ] && [ "$running" -eq 0 ] && [ "$age" -gt "$DEPLOY_STALE_SECONDS" ]; then
          jq -nc --arg fp "deploy-stale:$man:$phase:$started" --arg man "$man" \
            --arg phase "$phase" --arg started "$started" --arg pid "$pid" \
            --argjson age "$age" '
            {fp: $fp, kind: "deploy-failed",
             summary: ("guarded deploy left phase=" + $phase + " unfinished since " +
               $started + " (serverPid " + $pid + ", " + (($age / 60) | floor | tostring) +
               " min since last write) with no pc-deploy/deploy-drain process; manifest " + $man)}'
        fi ;;
    esac
  fi
  ver=$TMP/pc-deploy-verified.json
  if [ -r "$ver" ] && [ -n "$(readlink "$CLI_CURRENT" 2>/dev/null)" ]; then
    sha=$(jq -r '.sha // empty' "$ver" 2>/dev/null)
    cur=$(basename "$(readlink "$CLI_CURRENT")")
    age=$((NOW - $(mtime "$ver")))
    short=$(printf '%s' "$sha" | cut -c1-12)
    if [ -n "$short" ] && [ "$cur" != "$short" ] && [ "$running" -eq 0 ] && [ "$age" -gt "$DRIFT_SECONDS" ]; then
      jq -nc --arg fp "deploy-drift:$short:$cur" --arg ver "$ver" --arg short "$short" \
        --arg cur "$cur" --argjson age "$age" '
        {fp: $fp, kind: "deploy-failed",
         summary: ("installed CLI payload " + $cur + " does not match last verified deploy " +
           $short + "; verified receipt " + (($age / 60) | floor | tostring) +
           " min old, no deploy running; source " + $ver)}'
    fi
  fi
}

idle_obs() {
  agents=$(pc agent list --company-id "$COMPANY")
  inprog=$(pc issue list --company-id "$COMPANY" --status in_progress)
  backlog=$(pc issue list --company-id "$COMPANY" --status backlog)
  [ -n "$agents" ] && [ -n "$inprog" ] && [ -n "$backlog" ] || return 1
  printf '%s' "$agents" | jq -e 'type == "array"' >/dev/null 2>&1 || return 1
  printf '%s' "$inprog" | jq -e 'type == "array"' >/dev/null 2>&1 || return 1
  printf '%s' "$backlog" | jq -e 'type == "array"' >/dev/null 2>&1 || return 1
  jq -nc --argjson ag "$agents" --argjson ip "$inprog" --argjson bl "$backlog" \
    --argjson now "$NOW" --argjson idleSec "$IDLE_SECONDS" '
    def ep: sub("\\.[0-9]+Z$"; "Z") | fromdateiso8601 | floor;
    def age: . as $t | if $t == null then 1e9 else ($now - ($t | ep)) end;
    [ $ag[] | select(.lifecycleState == "ready" and .status == "idle"
        and (.adapterType == "opencode_local" or .adapterType == "paperclip_runner")) ]
    | map(. as $a
        | ([ $ip[] | select(.assigneeAgentId == $a.id and .status == "in_progress"
                and .activeRun == null and .monitorNextCheckAt == null
                and ((.blockerAttention.state // "none") == "none")
                and ((.updatedAt | age) > $idleSec)) ]
           + [ $bl[] | select(.assigneeAgentId == $a.id and ((.updatedAt | age) > $idleSec)) ]) as $q
        | select(($q | length) > 0)
        | {fp: ("idle-queue:" + $a.id + ":" +
                 ([ $q[].identifier ] | sort | join(","))),
           kind: "idle-queue",
           summary: ($a.name + " (" + $a.id + ", adapter " + $a.adapterType +
             ") is idle/ready with " + ($q | length | tostring) +
             " eligible issue(s) and no live run: " +
             ([ $q[] | .identifier + " [" + .status + "/" + (.priority // "none") +
                        "] last " + (.updatedAt // "unknown") ] | join("; ")))})
    | .[]
  '
}

# Provider auth is read from the mode-600 password file into a curl stdin config;
# it never appears in argv, output or logs.
oc_active_ids() {
  cfg=$1
  url=$(jq -r '.url // empty' "$cfg" 2>/dev/null)
  pwf=$(jq -r '.passwordFile // empty' "$cfg" 2>/dev/null)
  [ -n "$url" ] && [ -r "$pwf" ] || return 1
  auth=$(printf 'opencode:%s' "$(cat "$pwf")" | jq -Rs .) || return 1
  printf 'user = %s\n' "$auth" |
    curl -fsS --max-time 10 --config - "$url/api/session/active" 2>/dev/null |
    jq -r --arg u "$url" '
      .data // {} | to_entries[]
      | select((.value | type) == "object")
      | select((.value.type // "idle") != "idle")
      | $u + "|" + .key' 2>/dev/null
}

oc_bindings() {
  url=$1
  set -- "$BACKENDS"/*/server/paperclip-opencode-session-recovery/*.json
  [ -e "$1" ] || return 0
  jq -r --arg u "$url" 'select((.url // "") == $u) | .sessionId // empty' "$@" 2>/dev/null |
    LC_ALL=C sort -u
}

unbound_obs() {
  set -- "$BACKENDS"/*/server/shared-*.json
  [ -e "$1" ] || return 0
  prev=$(cat "$SEEN" 2>/dev/null || echo '{}')
  printf '%s' "$prev" | jq -e 'type == "object"' >/dev/null 2>&1 || prev='{}'
  list=$SEEN.list
  : >"$list" || return 1
  for cfg in "$@"; do
    [ -r "$cfg" ] || continue
    rows=$(oc_active_ids "$cfg") || { rm -f "$list"; return 1; }
    [ -n "$rows" ] || continue
    url=$(jq -r '.url' "$cfg" 2>/dev/null)
    bound=$(oc_bindings "$url")
    for id in $rows; do
      sid=${id#*|}
      printf '%s\n' "$bound" | LC_ALL=C grep -Fx -- "$sid" >/dev/null 2>&1 && continue
      printf '%s\n' "$id" >>"$list"
    done
  done
  ids=$(jq -R -s 'split("\n") | map(select(length > 0))' "$list")
  fresh=$(jq -nc --argjson prev "$prev" --argjson ids "$ids" --argjson now "$NOW" '
    reduce $ids[] as $k ({}; .[$k] = ($prev[$k] // $now))')
  printf '%s\n' "$fresh" >"$SEEN.tmp" && mv "$SEEN.tmp" "$SEEN"
  rm -f "$list"
  printf '%s' "$fresh" | jq -r 'to_entries[] | "\(.value)\t\(.key)"' |
    while IFS='	' read -r first id; do
      [ -n "$id" ] || continue
      held=$((NOW - first))
      [ "$held" -ge "$UNBOUND_SECONDS" ] || continue
      url=${id%%|*}; sid=${id#*|}
      hostport=${url#*://}
      jq -nc --arg fp "unbound-session:$hostport:$sid" --arg sid "$sid" \
        --arg hp "$hostport" --argjson held "$held" --arg at "$(nowiso_of "$first")" '
        {fp: $fp, kind: "unbound-session",
         summary: ("OpenCode session " + $sid + " is active on " + $hp +
           " with no Paperclip binding journal entry for " + (($held / 60) | floor | tostring) +
           " min (first seen " + $at + "); source " +
           "backends/*/server/paperclip-opencode-session-recovery/*.json")}'
    done
}

render_notice() { # stdin: pending array; $1 label
  jq -r --arg at "$NOWISO" --arg self "$SELF" --arg label "$1" '
    ($label + " at " + $at + "\nsource: " + $self +
     "\nobserver: read-only (no restart, redeploy, steer or repair performed).\n") as $head
    | if length == 0 then empty
      else (if length > 8 then .[0:8] else . end) as $shown
        | $head + "\n" +
          ([ $shown[] | "[" + .kind + "] " + .summary ] | join("\n")) +
          (if length > 8 then
             "\n[" + (length | tostring) + " exceptions total; " +
             ((length - 8) | tostring) + " more not shown]" else "" end)
      end
  '
}

sha_key() { printf 'sco466|%s|%s' "$1" "$2" | shasum -a 256 | cut -c1-24; }

obsf=$DIR/../runtime/obs.$$.jsonl
: >"$obsf" || exit 2
degraded=0
acceptance_obs >>"$obsf" 2>/dev/null || degraded=1
deploy_obs >>"$obsf" 2>/dev/null || degraded=1
idle_obs >>"$obsf" 2>/dev/null || degraded=1
unbound_obs >>"$obsf" 2>/dev/null || degraded=1
obs=$(jq -sc '.' "$obsf" 2>/dev/null) || obs='[]'
[ -n "${SCO466_KEEP_OBS:-}" ] || rm -f "$obsf"
if [ "$degraded" -eq 1 ]; then
  emit "$(jq -nc --arg at "$NOWISO" --argjson pid "$$" '{at: $at, pid: $pid, degraded: true,
    note: "a required source was unavailable; no notice posted and no exception resolved"}')"
  exit 0
fi

prev=$(cat "$STATE" 2>/dev/null || echo '{}')
printf '%s' "$prev" | jq -e 'type == "object"' >/dev/null 2>&1 || prev='{}'
plan=$(jq -nc --argjson prev "$prev" --argjson obs "$obs" --argjson now "$NOW" \
  --arg target "$TARGET" --argjson resolveAfter "$RESOLVE_AFTER" \
  -f "$DIR/state.jq") || {
  emit "$(jq -nc --arg at "$NOWISO" --argjson pid "$$" '{at: $at, pid: $pid,
    error: "state transition failed"}')"
  exit 0
}
pending=$(printf '%s' "$plan" | jq -c '.pending')
resolved=$(printf '%s' "$plan" | jq -c '.resolved')
serial=$(printf '%s' "$plan" | jq -r '.state.postSerial')
npending=$(printf '%s' "$pending" | jq -r 'length')
nresolved=$(printf '%s' "$resolved" | jq -r 'length')

printf '%s' "$plan" | jq -c '.state' >"$STATE.tmp" && mv "$STATE.tmp" "$STATE" || exit 2

posted=0; cid=''
if [ "$npending" -gt 0 ] && [ "$DRY" != 1 ]; then
  fps=$(printf '%s' "$pending" | jq -r '[.[].fp] | sort | join("|")')
  key=$(sha_key "$serial" "$fps")
  body=$(printf '%s' "$pending" | render_notice "SCO-466 exception")
  receipt=$(env -i PATH="$PATH" HOME="$HOME" "$PCC" send "$TARGET" --session "$SESSION" \
    --kind conflict --key "$key" --text "$body" 2>/dev/null)
  cid=$(printf '%s' "$receipt" | jq -r '.commentId // empty' 2>/dev/null)
  if [ -n "$cid" ]; then
    posted=1
    jq --argjson p "$pending" --arg cid "$cid" --arg at "$NOWISO" '
      .exceptions |= with_entries(.key as $k |
        if ([ $p[].fp ] | index($k)) != null
        then {key: $k,
              value: (.value + {notified: true, postedCommentId: $cid, postedAt: $at,
                                missingSinceEpoch: null})}
        else . end)
      | .postSerial = ((.postSerial // 0) + 1)' "$STATE" >"$STATE.tmp" &&
      mv "$STATE.tmp" "$STATE" || posted=0
  fi
fi

rposted=0; rcid=''
if [ "$nresolved" -gt 0 ] && [ "$DRY" != 1 ]; then
  fps=$(printf '%s' "$resolved" | jq -r '[.[].fp] | sort | join("|")')
  key=$(sha_key "r" "$serial|$fps")
  body=$(printf '%s' "$resolved" | jq -c 'map({fp: "", kind: "resolved", summary: (.summary + " (was comment " + (.postedCommentId // "none") + ")")})' | render_notice "SCO-466 exceptions resolved")
  receipt=$(env -i PATH="$PATH" HOME="$HOME" "$PCC" send "$TARGET" --session "$SESSION" \
    --kind progress --key "$key" --text "$body" 2>/dev/null)
  rcid=$(printf '%s' "$receipt" | jq -r '.commentId // empty' 2>/dev/null)
  if [ -n "$rcid" ]; then
    rposted=1
    jq '.postSerial = ((.postSerial // 0) + 1)' "$STATE" >"$STATE.tmp" &&
      mv "$STATE.tmp" "$STATE" || true
  fi
fi

receipt=$(jq -nc --arg at "$NOWISO" --argjson pid "$$" --argjson obs "$obs" \
  --argjson pending "$pending" --argjson resolved "$resolved" --arg cid "$cid" \
  --arg rcid "$rcid" --argjson posted "$posted" --argjson rposted "$rposted" \
  --argjson dry "$([ "$DRY" = 1 ] && echo 1 || echo 0)" '
  {at: $at, pid: $pid, observed: ($obs | length), pending: ($pending | length),
   resolved: ($resolved | length), posted: ($posted == 1), commentId: $cid,
   resolutionPosted: ($rposted == 1), resolutionCommentId: $rcid,
   dryRun: ($dry == 1),
   pendingFps: [ $pending[].fp ], resolvedFps: [ $resolved[].fp ]}')
if [ -n "$receipt" ]; then
  emit "$receipt"
else
  emit "$(jq -nc --arg at "$NOWISO" --argjson pid "$$" '{at: $at, pid: $pid,
    error: "receipt render failed"}')"
fi
exit 0

