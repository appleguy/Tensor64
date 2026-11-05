# SCO-589 porting artifact and continuation cursor

Delivered the versioned in-repository HOST primitive package for SCO-589
(packed numerical ABI v2 consolidation), from the SCO-340 scratch work.
Changes are confined to `benchmarks/n64/kernels/abi_v2/` on canonical main.
Source scratch remains untouched. This is a one-time port record, not a new
program-status or owner-requirements document.

## What landed

- 24 runtime Python modules, package version `2.0.0` / numerical `ABI_VERSION=2`.
  Runtime sibling imports are package-relative; test imports are package-qualified.
- 29 C primitive sources, byte-identical to the scratch sources. The comparison
  result is in `c-source-comparison.log`; the parent kernels are read-only
  dependencies, with the existing targeted source hashes retained in tests.
- 81 active test files from the 85 scratch `test_*_v2.py` files. The resulting
  unittest discovery executes 187 tests, including inherited fixture tests.
- `ABI_V2.md` is the one-page operation map; `OPERATIONS.md` expands the contracts.
- `_build.py` routes class fixtures, per-test libraries, generated C, and compiler
  intermediate files into `/Volumes/NVM/AI_Agent_Runtime/tmp/`, using temporary
  directories cleaned on context/process exit. Builds use the executing CPU's
  native target plus no-fast-math and no FP contraction.

The exporter retains the packing/decoding functions and the supplied-model
dequantization adapter. Its unrelated checkpoint/tokenizer parity CLI and
route-forcing/replay audit helpers were omitted. No scratch paths or mutable
training-source imports are required by the active suite.

## Test relocation decisions

Historical source-hash assertions against `experiments/` and the old
`e2e_decoder_v1/` reader were outside this task's read scope. The numerical
assertions were retained where possible, with explicitly synthetic fixtures:

- Engram address/multiplier tests use `_test_reference.py` (batched tensor
  arithmetic) and the separate scalar/C implementations. This does not bind
  addresses to a checkpoint. Table sizes and vocabulary sentinels are explicit.
- Expert dispatch uses an independent one-hot cumulative-count tensor reference;
  expert combination still compares against tensor indexed accumulation.
- Graph scheduling uses a small local configuration. Outer pass lineage and
  lookahead shifting use synthetic contract assertions, without extracting or
  executing a training class.
- Attention position masks, residual association, packed row stride, and weight
  signed-zero controls preserve their numerical assertions; source-text
  inspection was removed. The signed-zero test asserts the packed decoder's
  behavior, without making a new QAT equivalence claim.

Four external integration tests are retained verbatim as **non-executable text**
in `porting-artifact-excluded/`, outside discovery:

| Original test | Reason it is not part of primitive acceptance |
|---|---|
| `test_bmm_layout_repair_v2.py` | Imports mutable training fake-quant and binds a historical model layout. |
| `test_rotary_chunks_v2.py` | Imports the external training RoPE implementation; no RoPE primitive was supplied in this port. |
| `test_sigmoid_checkpoint_hook_v2.py` | Tests a checkpoint audit monkey-patch, rather than the sigmoid primitive. |
| `test_engram_c_reader_v2.py` | Extracts/includes the old decoder source outside `kernels/`; local packed readers and expansion remain tested. |

## Verification

Run from `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python -m unittest discover -s benchmarks/n64/kernels/abi_v2
```

Final source run: **187 tests, 16.886 seconds, OK, no skips**. The captured run
sets `PYTHONDONTWRITEBYTECODE=1` to avoid incidental cache writes; the test command
and test behavior are otherwise identical. Raw streams are separate:
`unittest.stdout.log`, `unittest.stderr.log`. The initial run had one relocation
error (a C source resolved from cwd); it was fixed before the successful runs.
The later rerun verified package-qualified test imports and NVM compiler TMPDIR.

Host: Mac14,8 / Apple M2 Ultra, 24 physical/logical CPUs; macOS arm64;
Apple Clang 21.0.0; Python 3.12; NumPy 2.5.4; CPU PyTorch 2.14.1.
`compiler-driver.log` records `-mcpu=native` resolving to `apple-m2` / arm64
with the detected instruction features. `native-architecture.log` confirms a
thin arm64 dylib. `native-disassembly.log` records separate vector/scalar
multiply and scalar add instructions in the linear reference, with no fused
multiply-add instructions. These are host build checks, not physical N64 evidence.
No dylib, object, shared object, checkpoint, or generated binary belongs in Git.

## Next seat

SCO-590 (scalar oracle) can import modules from this package and use the single
test command above. Existing norm/head alternatives intentionally export the
same symbols and must be built as separate libraries, following their fixtures.
The checked normalizer and FP32-head selection contracts are documented; older
candidate/base paths remain comparison controls, with different failure and
selection behavior stated explicitly.

Do not treat this package test result as full ABI v2 deployment acceptance.
Complete independent packed and RSP-oracle graphs, checkpoint comparison, and
20 public prompts × 64 generated tokens remain open in the successor chain.
Host-libm and experimental Q30 approximation behavior remain distinct.
No training, teacher scoring, lockbox use, GPU, SC64, console, WRX80, spend,
or clean-data claim occurred. Other agents' dirty files were preserved.
