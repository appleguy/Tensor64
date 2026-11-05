# Local host and Ares reproduction

Use the canonical Tensor64 repository on the M2 Ultra Mac. Build outputs belong in a new private evidence directory, never over the accepted ROM. This recipe runs no physical hardware and needs no external network.

```bash
repo=/Volumes/NVM/AI_Coding_Projects/Tensor64
src=$repo/experiments/neural_life/pair_v17_v16
evidence=/Volumes/NVM/Tensor64-Private/working/t31-pair-reproduction
mkdir -p "$evidence/experiment"
bash "$src/rebuild_guard.sh" "$repo" "$evidence/guard-before" a0c07dfc
GOARM64=v8.5 CGO_ENABLED=0 /opt/homebrew/bin/go build \
  -o /Volumes/NVM/AI_Agent_Runtime/tmp/t31-pair-reproduction "$src/experiment.go"
runner=/Volumes/NVM/AI_Agent_Runtime/tmp/t31-pair-reproduction
"$runner" -mode build -out "$evidence/experiment"
IFS= read -r snapshot < "$evidence/experiment/scratch_path.txt"
"$runner" -mode run -out "$evidence/experiment" -scratch "$snapshot"
"$runner" -mode analyze -out "$evidence/experiment"
"$runner" -mode video -out "$evidence/experiment"
"$runner" -mode video-native -out "$evidence/experiment"
"$runner" -mode replay -out "$evidence/experiment" -scratch "$snapshot"
"$runner" -mode replay-ares -out "$evidence/experiment" -scratch "$snapshot"
bash "$src/rebuild_guard.sh" "$repo" "$evidence/guard-after" a0c07dfc
```

Allow one 72-second capture window and one independent 72-second replay window. Four Ares instances run concurrently; native captures use wall pacing. Ares must emit the CPU-only loader-failure receipt; the runner rejects captures that enable Vulkan. Ares emits guest cache warnings in the retained raw logs; these do not measure physical cache behavior.

`build` snapshots the pinned revisions into visible NVM scratch and injects only experiment hooks. `run-host` recompiles and repeats just the native paced captures using an existing snapshot. `replay` executes the native model unpaced and compares complete raw stdout hashes. `replay-ares` compares guest EVENT/METRIC fields over the common prefix, ignoring host receipt timestamps. `video` uses default-seed pixels only and requires the installed local FFmpeg; `video-native` emits smaller native-resolution attachment copies.

The program checks the existing accepted V16 ROM before a build. The guard additionally rebuilds and checks its complete digest, stopping on mismatch. All CLI paths are explicit; none writes a production source or ROM. Do not run `owner_choice.json` as part of reproduction.

Focused validation:

```bash
/opt/homebrew/bin/go test -race "$src/experiment.go" "$src/experiment_test.go"
/opt/homebrew/bin/go vet "$src/experiment.go"
bash -n "$src/rebuild_guard.sh"
```

Retain bulky captures and binaries privately. Text evidence and this harness are committed only under `experiments/neural_life/pair_v17_v16/`. Scratch snapshots can be archived with their recorded `scratch_path.txt`; no automatic text deletion is configured.
