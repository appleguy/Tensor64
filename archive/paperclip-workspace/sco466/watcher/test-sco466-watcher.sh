#!/bin/sh
# SCO-466 synthetic fixtures: 3 positive + 3 negative scenarios, plus a
# suppressed identical repeat. Fixtures never touch real Paperclip state: they
# replace the CLI, pcc, provider probe, clock and all roots.
set -u
umask 077
PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
export PATH
HERE=$(cd "$(dirname "$0")" && pwd -P)
WATCHER=$HERE/sco466-watcher.sh
[ -x "$WATCHER" ] || { echo "missing $WATCHER" >&2; exit 2; }
BASE=${SCO466_TEST_TMP:-/private/var/folders/6l/9nl1t3hn39j5wcpkwlrp6xw00000gn/T}
FIX=$(mktemp -d "$BASE/sco466-fixtures.XXXXXX") || exit 2
[ -n "${SCO466_TEST_KEEP:-}" ] || trap 'rm -rf "$FIX"' EXIT
ROOT=$FIX/paperclip
NOW=1793664000
PASS=0; FAIL=0
pass() { PASS=$((PASS + 1)); printf 'PASS %s\n' "$*"; }
fail() { FAIL=$((FAIL + 1)); printf 'FAIL %s\n' "$*"; }
iso() { date -u -r "$1" '+%Y-%m-%dT%H:%M:%SZ'; }
mtime() { TZ=UTC touch -t "$(date -u -r "$1" '+%Y%m%d%H%M.%S')" "$2"; }

mkdir -p "$ROOT/bin" "$ROOT/backends/oc/server/paperclip-opencode-session-recovery" \
  "$FIX/tmp" "$FIX/accept/acceptance-evidence" "$FIX/bodies" "$FIX/issues" \
  "$FIX/comments" "$FIX/runs" "$FIX/fakebin" "$FIX/root"
: >"$FIX/sends.log"; : >"$FIX/log.jsonl"

cat >"$ROOT/bin/pc" <<EOF
#!/bin/sh
FIX=$FIX
set -u
case "\$1 \$2" in
  "agent list") cat "\$FIX/agents.json" 2>/dev/null || echo '[]';;
  "issue list") st=
    shift 2
    while [ \$# -gt 0 ]; do case "\$1" in --status) st=\$2; shift 2;; *) shift;; esac; done
    cat "\$FIX/issues-\${st:-none}.json" 2>/dev/null || echo '[]';;
  "issue get") cat "\$FIX/issues/\$3.json" 2>/dev/null || echo '{}';;
  "issue comments") cat "\$FIX/comments/\$3.json" 2>/dev/null || echo '[]';;
  "issue runs") cat "\$FIX/runs/\$3.json" 2>/dev/null || echo '[]';;
  *) echo '[]';;
esac
EOF
cat >"$ROOT/bin/pcc" <<EOF
#!/bin/sh
FIX=$FIX
key=; text=; kind=; sess=
while [ \$# -gt 0 ]; do
  case "\$1" in
    --key) key=\$2; shift 2;; --text) text=\$2; shift 2;;
    --kind) kind=\$2; shift 2;; --session) sess=\$2; shift 2;; *) shift;;
  esac
done
n=\$(( \$(wc -l < "\$FIX/sends.log" 2>/dev/null || echo 0) + 1 ))
printf '%s\n' "\$kind|\$sess|\$key" >>"\$FIX/sends.log"
printf '%s\n' "\$text" >"\$FIX/bodies/\$n.txt"
printf '{"issue":"SCO-435","created":true,"commentId":"c-%s"}\n' "\$n"
EOF
cat >"$FIX/fakebin/curl" <<EOF
#!/bin/sh
FIX=$FIX
cat >/dev/null 2>&1
cat "\$FIX/active.json" 2>/dev/null || printf '{"data":{}}\n'
EOF
chmod +x "$ROOT/bin/pc" "$ROOT/bin/pcc" "$FIX/fakebin/curl"

# Provider fixture: one route, sessions listed in active.json; journal bindings
# in the recovery directory decide bound vs unbound.
jq -n --arg u "http://127.0.0.1:19999" '{url: $u, passwordFile: "'"$FIX"'/pw"}' \
  >"$ROOT/backends/oc/server/shared-test.json"
printf 'fixture\n' >"$FIX/pw"
printf '{"data":{}}\n' >"$FIX/active.json"

state_reset() { rm -f "$FIX/state.json" "$FIX/unbound-seen.json" "$FIX/sends.log"
  : >"$FIX/sends.log"; }
agents_none() { printf '[]\n' >"$FIX/agents.json"
  printf '[]\n' >"$FIX/issues-in_progress.json"; printf '[]\n' >"$FIX/issues-backlog.json"; }
case_reset() { set -- "$FIX"/accept/acceptance-evidence/*; [ -e "$1" ] && rm -rf "$@" || true; }

run() { # $1 = clock epoch; sets DELTA = sends caused by this run
  before=$(wc -l <"$FIX/sends.log" 2>/dev/null || echo 0)
  SCO466_ROOT=$ROOT SCO466_PC=$ROOT/bin/pc SCO466_PCC=$ROOT/bin/pcc \
  SCO466_TMP=$FIX/tmp SCO466_ACCEPT=$FIX/accept SCO466_BACKENDS=$ROOT/backends \
  SCO466_CLI_CURRENT=$FIX/cli-current SCO466_STATE=$FIX/state.json \
  SCO466_SEEN=$FIX/unbound-seen.json SCO466_LOG=$FIX/log.jsonl \
  SCO466_LOCK=$FIX/lock SCO466_NOW=$1 SCO466_DEPLOY_RUNNING=0 \
  SCO466_PATH="$FIX/fakebin:$PATH" "$WATCHER" >"$FIX/run.out" 2>"$FIX/run.err"
  after=$(wc -l <"$FIX/sends.log" 2>/dev/null || echo 0)
  DELTA=$(( $(printf '%s' "$after" | tr -d ' ') - $(printf '%s' "$before" | tr -d ' ') ))
  printf '%s ' "$1" >>"$FIX/all.out"; cat "$FIX/run.out" >>"$FIX/all.out"
}
sends() { n=$(wc -l <"$FIX/sends.log"); printf '%s' "$n" | tr -d ' '; }
delta() { printf '%s' "$DELTA"; }
last_body() { n=$(sends); cat "$FIX/bodies/$n.txt" 2>/dev/null; }

# ---------------------------------------------------------------- positive 1
# Acceptance case with no material transition for 2 h; bound provider session.
state_reset; case_reset
agents_none
mkdir -p "$FIX/accept/acceptance-evidence/ACCEPT-20261102T210000Z-9001"
printf '%s\n' '1|test-route|agent-1|run-aaa1111|SCO-901' \
  >"$FIX/accept/acceptance-evidence/ACCEPT-20261102T210000Z-9001/cases.tsv"
jq -n --arg t "$(iso $((NOW - 7200)))" '{status:"in_progress", updatedAt:$t}' \
  >"$FIX/issues/SCO-901.json"
printf '[]\n' >"$FIX/comments/SCO-901.json"
jq -n --arg a "$(iso $((NOW - 8000)))" --arg b "$(iso $((NOW - 7900)))" \
  '[{status:"interrupted", startedAt:$a, finishedAt:$b}]' >"$FIX/runs/SCO-901.json"
jq -n --arg u "http://127.0.0.1:19999" '{url:$u, sessionId:"ses_bound", agentId:"agent-1", runId:"run-1"}' \
  >"$ROOT/backends/oc/server/paperclip-opencode-session-recovery/b1.json"
printf '{"data":{"ses_bound":{"type":"running"}}}\n' >"$FIX/active.json"
run "$NOW"
[ "$(delta)" = 1 ] && pass "P1 acceptance stall posts once" || fail "P1 expected 1 send, got $(delta)"
grep -q 'acceptance-stall' "$FIX/bodies/1.txt" 2>/dev/null && pass "P1 body names acceptance-stall" || fail "P1 body lacks acceptance-stall"
grep -q 'SCO-901' "$FIX/bodies/1.txt" 2>/dev/null && pass "P1 body carries original issue" || fail "P1 body lacks issue"
grep -q 'run-aaa1' "$FIX/bodies/1.txt" 2>/dev/null && pass "P1 body carries case run" || fail "P1 body lacks run"
grep -q 'cases.tsv row 1' "$FIX/bodies/1.txt" 2>/dev/null && pass "P1 body cites evidence path" || fail "P1 body lacks evidence path"
grep -q '"posted":true' "$FIX/log.jsonl" 2>/dev/null && pass "P1 receipt is written to the log file" || fail "P1 log has no posted receipt"
grep -q '"commentId":"c-1"' "$FIX/log.jsonl" 2>/dev/null && pass "P1 receipt records the comment id" || fail "P1 receipt lacks comment id"

# ---------------------------------------------------------------- positive 2
# Guarded deploy stuck in a drain phase, unfinished, no deploy process.
state_reset; case_reset; agents_none
rm -f "$ROOT"/backends/oc/server/paperclip-opencode-session-recovery/b1.json
printf '{"data":{}}\n' >"$FIX/active.json"
: >"$FIX/tmp/pc-deploy-drain-4242.json"
jq -n --arg s "$(iso $((NOW - 3600)))" \
  '{phase:"quiescent", finishedAt:null, startedAt:$s, serverPid:12345}' \
  >"$FIX/tmp/pc-deploy-drain-4242.json"
mtime $((NOW - 3600)) "$FIX/tmp/pc-deploy-drain-4242.json"
run "$NOW"
[ "$(delta)" = 1 ] && pass "P2 stale guarded deploy posts once" || fail "P2 expected 1 send, got $(delta)"
grep -q 'deploy-failed' "$FIX/bodies/1.txt" 2>/dev/null && pass "P2 body names deploy-failed" || fail "P2 body lacks deploy-failed"
grep -q 'quiescent' "$FIX/bodies/1.txt" 2>/dev/null && pass "P2 body carries manifest phase" || fail "P2 body lacks phase"

# ---------------------------------------------------------------- positive 3
# Idle/ready admitted agent holding in_progress work, plus an unbound running
# provider session older than the 180 s continuity threshold.
state_reset; case_reset
rm -f "$FIX/tmp/pc-deploy-drain-4242.json"
jq -n --arg t "$(iso $((NOW - 7200)))" \
  '[{id:"agent-idle", name:"Fixture Idle", lifecycleState:"ready", status:"idle",
     adapterType:"paperclip_runner"}]' >"$FIX/agents.json"
jq -n --arg t "$(iso $((NOW - 7200)))" \
  '[{identifier:"SCO-902", status:"in_progress", priority:"high",
     assigneeAgentId:"agent-idle", activeRun:null, monitorNextCheckAt:null,
     blockerAttention:{state:"none"}, updatedAt:$t}]' >"$FIX/issues-in_progress.json"
printf '[]\n' >"$FIX/issues-backlog.json"
jq -n --arg t "$(iso $((NOW - 7200)))" '{status:"in_progress", updatedAt:$t}' \
  >"$FIX/issues/SCO-902.json"
printf '[]\n' >"$FIX/comments/SCO-902.json"
printf '[]\n' >"$FIX/runs/SCO-902.json"
printf '{"data":{"ses_unbound":{"type":"running"}}}\n' >"$FIX/active.json"
run "$NOW"
[ "$(delta)" = 1 ] && pass "P3 idle agent with queued work posts on first sight" || fail "P3 first run sent $(delta)"
grep -q 'idle-queue' "$FIX/bodies/1.txt" 2>/dev/null && pass "P3 body names idle-queue" || fail "P3 body lacks idle-queue"
grep -q 'SCO-902' "$FIX/bodies/1.txt" 2>/dev/null && pass "P3 body carries queued issue" || fail "P3 body lacks queued issue"
grep -q 'ses_unbound' "$FIX/bodies/1.txt" 2>/dev/null && fail "P3 young unbound session announced too early" \
  || pass "P3 first run stays quiet on the unbound session"
run $((NOW + 400))
[ "$(delta)" = 1 ] && pass "P3 unbound session becomes actionable past continuity gate" || fail "P3 expected 1 send, got $(delta)"
grep -q 'unbound-session' "$FIX/bodies/2.txt" 2>/dev/null && pass "P3 body names unbound-session" || fail "P3 body lacks unbound-session"
grep -q 'ses_unbound' "$FIX/bodies/2.txt" 2>/dev/null && pass "P3 body carries provider session" || fail "P3 body lacks session id"
grep -q 'idle-queue' "$FIX/bodies/2.txt" 2>/dev/null && fail "P3 re-announced the already posted idle-queue" \
  || pass "P3 second notice omits the already posted exception"
[ -n "$(jq -r '.exceptions["unbound-session:127.0.0.1:19999:ses_unbound"].notified // empty' "$FIX/state.json" 2>/dev/null)" ] \
  && pass "P3 state records the posted exception" || fail "P3 state missing posted entry"

# ------------------------------------------------------- suppressed repeat
run $((NOW + 400))
[ "$(delta)" = 0 ] && pass "R1 identical repeat posts nothing" || fail "R1 repeat added $(delta) sends"
grep -q '"posted":true' "$FIX/run.out" 2>/dev/null && fail "R1 repeat claimed a post" \
  || pass "R1 receipt reports no new post"
grep -q '"posted":false' "$FIX/log.jsonl" 2>/dev/null && pass "R1 suppressed run is logged" \
  || fail "R1 log missing the suppressed receipt"

# ---------------------------------------------------------------- resolution
# The two announced exceptions clear; inside the hysteresis window nothing is
# posted, and past it exactly one progress notice closes them and drops them.
printf '[]\n' >"$FIX/agents.json"
printf '[]\n' >"$FIX/issues-in_progress.json"; printf '[]\n' >"$FIX/issues-backlog.json"
printf '{"data":{}}\n' >"$FIX/active.json"
run $((NOW + 500))
[ "$(delta)" = 0 ] && pass "X1 absence inside resolution hysteresis stays quiet" || fail "X1 posted $(delta)"
run $((NOW + 1600))
[ "$(delta)" = 1 ] && pass "X2 cleared exceptions post one resolution notice" || fail "X2 expected 1 send, got $(delta)"
n=$(sends); grep -q '^progress|' "$FIX/sends.log" && pass "X2 resolution uses kind progress" \
  || fail "X2 resolution kind is not progress"
grep -q 'resolved' "$FIX/bodies/$n.txt" 2>/dev/null && pass "X2 body marks the exceptions resolved" \
  || fail "X2 body lacks a resolved entry"
grep -q 'was comment c-' "$FIX/bodies/$n.txt" 2>/dev/null && pass "X2 body cites the original comment" \
  || fail "X2 body lacks the original comment id"
[ "$(jq -r '.exceptions | length' "$FIX/state.json" 2>/dev/null)" = 0 ] \
  && pass "X2 state drops the resolved entries" || fail "X2 state kept resolved entries"
grep -q '"resolutionPosted":true' "$FIX/log.jsonl" && pass "X2 receipt records the resolution post" \
  || fail "X2 receipt lacks resolutionPosted"

# ---------------------------------------------------------------- negative 1
# Everything healthy: done case, finished deploy, bound session, running agent.
state_reset; case_reset
mkdir -p "$FIX/accept/acceptance-evidence/ACCEPT-20261102T220000Z-9002"
printf '%s\n' '1|test-route|agent-1|run-bbb2222|SCO-903' \
  >"$FIX/accept/acceptance-evidence/ACCEPT-20261102T220000Z-9002/cases.tsv"
jq -n --arg t "$(iso $((NOW - 7200)))" '{status:"done", updatedAt:$t}' >"$FIX/issues/SCO-903.json"
printf '[]\n' >"$FIX/comments/SCO-903.json"; printf '[]\n' >"$FIX/runs/SCO-903.json"
jq -n --arg s "$(iso $((NOW - 3600)))" --arg f "$(iso $((NOW - 3000)))" \
  '{phase:"restarted-healthy", startedAt:$s, finishedAt:$f}' >"$FIX/tmp/pc-deploy-drain-5151.json"
jq -n --arg f "$(iso $((NOW - 3000)))" '{sha:"abcdef1234567890", finishedAt:$f}' >"$FIX/tmp/pc-deploy-verified.json"
mkdir -p "$FIX/cli/installs/git"; ln -sfn "$FIX/cli/installs/git/abcdef123456" "$FIX/cli-current"
jq -n --arg u "http://127.0.0.1:19999" '{url:$u, sessionId:"ses_bound", agentId:"agent-1"}' \
  >"$ROOT/backends/oc/server/paperclip-opencode-session-recovery/b1.json"
printf '{"data":{"ses_bound":{"type":"running"}}}\n' >"$FIX/active.json"
jq -n --arg t "$(iso $((NOW - 7200)))" \
  '[{id:"agent-run", name:"Fixture Running", lifecycleState:"ready", status:"running",
     adapterType:"opencode_local"}]' >"$FIX/agents.json"
printf '[]\n' >"$FIX/issues-in_progress.json"; printf '[]\n' >"$FIX/issues-backlog.json"
run "$NOW"
[ "$(delta)" = 0 ] && pass "N1 healthy system posts nothing" || fail "N1 posted $(delta)"

# ---------------------------------------------------------------- negative 2
# Fresh activity: case updated minutes ago, deploy drain in flight.
state_reset; case_reset
mkdir -p "$FIX/accept/acceptance-evidence/ACCEPT-20261102T220000Z-9003"
printf '%s\n' '1|test-route|agent-1|run-ccc3333|SCO-904' \
  >"$FIX/accept/acceptance-evidence/ACCEPT-20261102T220000Z-9003/cases.tsv"
jq -n --arg t "$(iso $((NOW - 300)))" '{status:"in_progress", updatedAt:$t}' >"$FIX/issues/SCO-904.json"
printf '[]\n' >"$FIX/comments/SCO-904.json"; printf '[]\n' >"$FIX/runs/SCO-904.json"
rm -f "$FIX/tmp/pc-deploy-drain-5151.json"
jq -n --arg s "$(iso $((NOW - 60)))" \
  '{phase:"draining", finishedAt:null, startedAt:$s, serverPid:999}' >"$FIX/tmp/pc-deploy-drain-6161.json"
mtime $((NOW - 60)) "$FIX/tmp/pc-deploy-drain-6161.json"
run "$NOW"
[ "$(delta)" = 0 ] && pass "N2 fresh case and in-flight deploy post nothing" || fail "N2 posted $(delta)"

# ---------------------------------------------------------------- negative 3
# Paused agent with stale work and a young unbound session stay quiet.
state_reset; case_reset; rm -f "$FIX/tmp/pc-deploy-drain-6161.json"
printf '{"data":{"ses_new":{"type":"running"}}}\n' >"$FIX/active.json"
jq -n \
  '[{id:"agent-paused", name:"Fixture Paused", lifecycleState:"paused", status:"paused",
     adapterType:"paperclip_runner"}]' >"$FIX/agents.json"
jq -n --arg t "$(iso $((NOW - 9000)))" \
  '[{identifier:"SCO-905", status:"in_progress", priority:"high",
     assigneeAgentId:"agent-paused", activeRun:null, monitorNextCheckAt:null,
     blockerAttention:{state:"none"}, updatedAt:$t}]' >"$FIX/issues-in_progress.json"
run "$NOW"
[ "$(delta)" = 0 ] && pass "N3 paused agent and young unbound session post nothing" || fail "N3 posted $(delta)"
run $((NOW + 100))
[ "$(delta)" = 0 ] && pass "N3 short unbound age still below threshold" || fail "N3 posted $(delta)"

printf '\n%s passed, %s failed (fixtures %s)\n' "$PASS" "$FAIL" "$FIX"
[ "$FAIL" -eq 0 ]
