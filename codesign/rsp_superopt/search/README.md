# Reproduce T-23

Run from canonical Tensor64 main on the Mac Pro. This directory contains research
tools and independent default-off patches, not a production kernel promotion.
Python is used to extend the existing Python verifier and issue-model APIs;
there are no new fleet/ops services or external dependencies. No network,
GPU, WRX80, emulator GUI or physical-console access is needed.

The retained run used T-22's pinned libraries at
`/Volumes/NVM/Tensor64-Private/rsp-equiv/T-22/engine/`. The builder checks that
the recorded archive ABI and detected CPU match this host. On a different host,
first rebuild the verifier's libraries for that actual destination, following
its README and the native build policy.

```sh
task_tmp=/Volumes/NVM/AI_Agent_Runtime/tmp/T-23-replay
task_private=/Volumes/NVM/Tensor64-Private/rsp-superopt/T-23-replay
engine=/Volumes/NVM/Tensor64-Private/rsp-equiv/T-22/engine

python3 codesign/rsp_superopt/search/build_profile.py \
  --engine-dir "$engine" --outdir "$task_tmp/profile"

python3 codesign/rsp_superopt/search/search.py \
  --profile "$task_tmp/profile/profile.dylib" \
  --outdir "$task_private/u1" --unroll 1 --seed 2305 --attempts 16000
python3 codesign/rsp_superopt/search/search.py \
  --profile "$task_tmp/profile/profile.dylib" \
  --outdir "$task_private/u2" --unroll 2 --seed 2305 --attempts 16000
python3 codesign/rsp_superopt/search/search.py \
  --profile "$task_tmp/profile/profile.dylib" \
  --outdir "$task_private/u4" --unroll 4 --seed 2305 --attempts 16000
python3 codesign/rsp_superopt/search/search.py \
  --profile "$task_tmp/profile/profile.dylib" \
  --outdir "$task_private/joint" --unroll 1 --seed 2306 --attempts 32000 \
  --objective joint

python3 codesign/rsp_superopt/search/export.py \
  --search "$task_private/u1/search.json" \
  --search "$task_private/u2/search.json" \
  --search "$task_private/u4/search.json" \
  --search "$task_private/joint/search.json" \
  --outdir "$task_tmp/overlays" --winners "$task_private/winners"

python3 codesign/rsp_superopt/search/bound.py \
  --export "$task_tmp/overlays/export.json" --out "$task_private/full-bound.json"

python3 codesign/rsp_superopt/search/validate.py \
  --export "$task_tmp/overlays/export.json" --engine-dir "$engine" \
  --profile "$task_tmp/profile/profile.dylib" --outdir "$task_private/validation"

env T23_PROFILE="$task_tmp/profile/profile.dylib" \
  python3 -m unittest codesign.rsp_superopt.search.test_search -v

python3 codesign/rsp_superopt/search/report.py \
  --validation "$task_private/validation/validation.json" \
  --bound "$task_private/full-bound.json" --export "$task_tmp/overlays/export.json" \
  --search "$task_private/u1/search.json" \
  --search "$task_private/u2/search.json" \
  --search "$task_private/u4/search.json" \
  --search "$task_private/joint/search.json" \
  --profile-dir "$task_tmp/profile" --private-root "$task_private" \
  --dest "$task_private"
```

The two unroll link failures are expected exclusions, retained with stderr.
Do not loop on those failures. The exporter tests every selected patch enabled
and disabled and checks exact instruction bytes in the linked full overlay.
`validate.py` uses one Ares instance per process, with no shared global emulator
state across threads. It runs 10,059 verifier tiles and 10,059 dual-issue profile
output checks per finalist. Final word order and counters are deterministic;
wall time, output paths and build-debug metadata need not be byte-identical.

Apply **one** `winners/wN.patch` with `git apply` only in a later authorized
kernel integration. Define `T64_RSP_SUPEROPT=N` for that patch. With the define
absent or zero, the overlay text matches baseline byte for byte. The current
work keeps `benchmarks/n64/kernels/rsp_scaled_i4.S` unchanged.

Read `frontier.md` for the conditional lower-bound proof and its limits. The
five patches are verified permutations. Cross-branch modulo scheduling, local
SSA renaming and algebraic rewriting are beyond the verifier's proof domain;
no universal under-5% impossibility claim is made for them.

### Centered row-pair prototype

`paired_gemv.py` is a standalone encoded 32×64 tile experiment, not an
integrated overlay or a selectable runtime kernel. It transforms a legacy
1,024-byte tile to centered row-pair bytes, saves/restores ACC_LO between
masked batches, and uses the seeded signed `vmacf` chain. Its output retains
the original row order and applies each group's scale/floor on the RSP.
With the pinned T-22 Ares and reference libraries, `N=10000` checks the 10,059
tile corpus plus eight all-zero/all-fifteen code and max-valid-scale edge tiles.
With the T-23 `PROFILE_LIBRARY`, it measures 514 body cycles (803 for the
scheduled baseline); prelude, dispatch and DMA are excluded. Its standalone
image is 1,092 bytes, including setup and BREAK; this is **not** a linked
production-overlay size. Runtime packing, overlay integration and hardware
validation remain necessary before this result can be used in a ROM.
