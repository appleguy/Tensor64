#!/bin/zsh -f
# One bounded, offline capture and verification job. Run under launchd so a
# heartbeat ending cannot terminate the recording. Inputs must already exist.
set -u
if (( $# != 2 )); then
    print -u2 'usage: capture_job.zsh PRIVATE_OUT SOURCE_DIR'
    exit 2
fi
out=$1
source_dir=$2
cd "$source_dir" || exit 2
if [[ -e "$out/ares_600.wav" || -e "$out/job_result.json" ]]; then
    print -u2 'refusing to overwrite an existing capture or job receipt'
    exit 2
fi
SECONDS=0
/usr/bin/time -p "$out/ares_audio" \
    "$out/stage/experiments/neural_composer/n64/neural_composer_audio_s0_rsp0.z64" \
    "$out/ares_600.wav" 600 \
    > "$out/capture_600.stdout" 2> "$out/capture_600.stderr"
capture_exit=$?
printf '{"capture_exit":%d,"wall_seconds":%d}\n' \
    "$capture_exit" "$SECONDS" > "$out/capture_result.json"
if (( capture_exit != 0 )); then
    printf '{"capture_exit":%d,"verification_run":false,"wall_seconds":%d}\n' \
        "$capture_exit" "$SECONDS" > "$out/job_result.json"
    exit "$capture_exit"
fi
/opt/homebrew/bin/go run verify.go "$out" 600 \
    > "$out/verify_600.stdout" 2> "$out/verify_600.stderr"
verify_exit=$?
printf '{"capture_exit":%d,"verification_run":true,"verify_exit":%d,"wall_seconds":%d}\n' \
    "$capture_exit" "$verify_exit" "$SECONDS" > "$out/job_result.json"
exit "$verify_exit"
