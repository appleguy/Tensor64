#!/bin/zsh -f
# Build an execution overlay, never from an uncommitted or moving source tree.
set -euo pipefail
if (( $# != 1 )); then
  print -u2 -- 'usage: package-q15.zsh CANDIDATE_COMMIT'
  exit 2
fi
umask 077
source_repo=${0:A:h:h:h:h:h}
receipt_scratch=/Volumes/NVM/AI_Agent_Runtime/tmp/t53-wake-triage
candidate_commit=$(git -C "$source_repo" rev-parse --verify "$1^{commit}")
stage_dir=$(mktemp -d "$receipt_scratch/q15-bundle.XXXXXXXX")
candidate_paths=(experiments/t64_quality/triton_q15.py experiments/t64_quality/test_triton_q15.py)
fixture_paths=(scripts/test_export_cdb3_x5v6_v1.py scripts/export_cdb3_x5v6_v1.py
  scripts/build_heldout_x5_pingpong_v3.py scripts/x5v6_moe.py
  docs/research_notes/t64-training/proof/t49-qat-q15/fixture.json)
git -C "$source_repo" archive --format=tar --output="$stage_dir/candidate.tar" "$candidate_commit" -- "${candidate_paths[@]}"
git -C "$source_repo" archive --format=tar --output="$stage_dir/fixture.tar" 2700813f -- "${fixture_paths[@]}"
tar -xf "$stage_dir/candidate.tar" -C "$stage_dir"
tar -xf "$stage_dir/fixture.tar" -C "$stage_dir"
overlay_file="$stage_dir/q15-candidate-overlay.tar"
tar -cf "$overlay_file" -C "$stage_dir" "${candidate_paths[@]}" "${fixture_paths[@]}"
zhash "$overlay_file" > "$stage_dir/overlay.sha256"
read -r overlay_hash overlay_name < "$stage_dir/overlay.sha256"
jq -n --arg commit "$candidate_commit" --arg overlaySha256 "$overlay_hash" \
  '{commit:$commit,overlaySha256:$overlaySha256,base:"2700813f+harness-8e8341df",fixtureDependencies:"2700813f",state:"CPU verification pending; CUDA incomplete; not wired"}' > "$stage_dir/q15-candidate-bundle.json"
# Verify the exact staged execution tree, including frozen-fixture dependencies.
verify_dir="$stage_dir/verify"
mkdir "$verify_dir"
tar -xf "$receipt_scratch/source-2700813f.tar" -C "$verify_dir"
tar -xf "$overlay_file" -C "$verify_dir"
cd "$verify_dir"
env TMPDIR=/Volumes/NVM/AI_Agent_Runtime/tmp OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python \
  -m experiments.t64_quality.test_triton_q15 --device cpu --out "$stage_dir/q15-bundle-cpu-qualification.json" \
  --write-fixture-state "$stage_dir/q15-frozen-fixture.pt"
jq -e '.success and .tests_run == 3 and (.cases | length) == 116 and (.fixture_state_hash | length) == 64' "$stage_dir/q15-bundle-cpu-qualification.json" >/dev/null
zhash "$stage_dir/q15-frozen-fixture.pt" > "$stage_dir/fixture.sha256"
read -r fixture_hash fixture_name < "$stage_dir/fixture.sha256"
jq --arg fixtureSha256 "$fixture_hash" '.state="Execution bundle CPU-verified; CUDA fixture incomplete; not wired" | .fixtureSha256=$fixtureSha256' "$stage_dir/q15-candidate-bundle.json" > "$stage_dir/bundle-verified.json"
cp "$overlay_file" "$receipt_scratch/q15-candidate-overlay.tar"
cp "$stage_dir/bundle-verified.json" "$receipt_scratch/q15-candidate-bundle.json"
cp "$stage_dir/q15-bundle-cpu-qualification.json" "$receipt_scratch/q15-bundle-cpu-qualification.json"
cp "$stage_dir/q15-frozen-fixture.pt" "$receipt_scratch/q15-frozen-fixture.pt"
print -- "Exact execution overlay CPU qualification passed; staging retained at $stage_dir"
