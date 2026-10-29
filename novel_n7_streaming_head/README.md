# SCO-179 / N7 certified output-head block skipping

**HOST / ANALYTIC; UNCLEAN.** Two conservative metadata schemes preserve the
existing fused integer argmax, but neither saves net bytes on the compatible
trained 8K head tested here. No production promotion or physical test is
recommended from these observations. See `report.md` for results,
`ABI_AND_BOUNDS.md` for the proof, and `LEDGER.md` for complete traffic/work/memory
accounting. There is no trained 16K observation or model-quality/fit claim.

Requirements: Python with NumPy, and Apple Clang on macOS (the recorded build
target). No PyTorch, GPU, emulator, ROM SDK, corpus or console access is needed.
All commands run from this directory. Native binaries are build products and
are intentionally not committed. `vendor/` is a source-hashed, unchanged copy
of the required canonical reference functions.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 build.py
PYTHONDONTWRITEBYTECODE=1 python3 harness.py --mode full --case random
PYTHONDONTWRITEBYTECODE=1 python3 harness.py --mode skip --case clustered --scheme centroid_l1
PYTHONDONTWRITEBYTECODE=1 python3 harness.py --mode both --case ties --block 128
PYTHONDONTWRITEBYTECODE=1 python3 validate.py
PYTHONDONTWRITEBYTECODE=1 python3 build.py --sanitize
PYTHONDONTWRITEBYTECODE=1 python3 validate.py --sanitize
PYTHONDONTWRITEBYTECODE=1 python3 evaluate.py --queries 16
```

`--mode full` directly invokes the pinned canonical full scan. `--mode skip`
runs the certificate path without the validation full scan; `--mode both`
checks full-score parity and every skipped row. `evaluate.py` records whole
two-factor head HOST timing, including bounds, and analytical DMA bytes.
Queries are identical across schemes/block sizes within each fixture family.
Results overwrite only this directory's `results/` files; preserve a prior
bundle before rerunning if needed.

The separately recorded trained-weight experiment used:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 evaluate.py --queries 16 --trained-export /Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1/export_v1
```

That optional input remains private and is not included in the deliverable.
The loader verifies whole-blob and section hashes, reads A and B, and uses only
generated hidden vectors; it reads no private text or token corpus. Checkpoint
identity and aggregate results are in `results/evaluation.json`. An 8K head is
not enlarged, tiled to 16K, tied to its input embedding, or called Arch A.

Native buffer sanitizer command:

```sh
clang -std=c11 -O1 -g -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all asan_smoke.c vendor/head_argmax.c vendor/gemv_i4.c vendor/norm_quant.c -o asan_smoke
./asan_smoke
```

Residuals apply to every artifact: integer-ABI-only exactness, no trained 16K
head, synthetic hidden distributions, UNCLEAN provenance with no clean-data
claim, unimplemented target DMA/lifetime schedule, and no EMU/SIM/PHYS or
VR4300 throughput result. A host compile, byte count or timing is not evidence
of physical execution, correctness or token throughput.
