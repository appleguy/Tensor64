#!/usr/bin/env bash
# Run on Studio. Stream compiling units to the Mac without staging source files.
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-/Volumes/NVM/T64-build/haidass-acc-20261228}
case "$target" in /Volumes/NVM/T64-build/haidass-acc-20261228*) ;; *) exit 2;; esac
rules=$(cat Makefile)
remote_build() { fleet-ssh -C "$target" mac.local "$@"; }
compile_unit() {
    remote_build bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hac "$rules" "$1"
}
emit_unit() {
    PYTHONPATH=/Volumes/sNVM/agent-work/tick-early-staging-20261227-deps \
      /Volumes/sNVM/agent-work/t64-update-env-20261225/venv/bin/python -B emit.py "$1"
}
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$target/obj"
remote_build 'test ! -e haidass_acc.z64'
for part in host control peeled embed guest; do
    emit_unit "$part" | compile_unit "$part"
done
emit_unit sdk/sc64aux.c | compile_unit sc64aux
emit_unit sdk/crash_recovery.c | compile_unit crash_recovery
emit_unit sdk/common/t64_status.c | compile_unit status
compile_unit haidass_acc.z64 </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.58
