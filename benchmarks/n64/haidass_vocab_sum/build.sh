#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=/Volumes/NVM/T64-build/haidass-vocab-sum-20261228
rom=haidass_vocab_sum.z64
rules=$(python3 -B generate.py Makefile)
fleet-ssh -C /Volumes/NVM/T64-build mac.local mkdir -p "$dest/obj"
fleet-ssh -C "$dest" mac.local test ! -e "$rom"
compile_stream() {
    fleet-ssh -C "$dest" mac.local bash -ec '
        export TMPDIR="$PWD/obj"
        make -B -f <(printf "%s\n" "$1") "$2"
    ' hvs "$rules" "$1"
}
for step in w8 host guest embed sc64aux crash_recovery status; do
    case "$step" in
        status) source=sdk/common/t64_status.c ;;
        sc64aux|crash_recovery) source="sdk/$step.c" ;;
        embed) source=embed.S ;;
        *) source=$step ;;
    esac
    python3 -B generate.py "$source" | compile_stream "$step"
done
python3 -B generate.py carrier | fleet-ssh -C "$dest" mac.local 'cat > obj/carrier.bin'
compile_stream "$rom" </dev/null
# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
