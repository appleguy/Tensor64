# rsp_equiv

Functional verifier for the final instruction words of `ScaledGemv_Batch` in
`benchmarks/n64/kernels/rsp_scaled_i4.S`. It extracts and expands the current
source: **218 instructions, 184 VU and 34 SU per 512 MACs**. Four loop iterations
produce a full **32-row × 64-column, 2,048-MAC tile**. Also supports the separate
`ScaledGemv_Run` `T64_RSP_OPP1` and padded epilogues (236 and 243 instructions).
The OPP1 define affects Run, not Batch, in this source revision.

The graph covers GPRs, vector bytes, ACC LO/MD/HI per lane, VCO/VCC/VCE,
byte-addressed DMEM aliases, loop-carried resources, and the terminal branch
and delay slot. `VMADH` preserves ACC_LO. Unknown addresses conservatively alias
all DMEM. The current Batch graph's unit-latency critical path is **177
instructions**. The 184 VU instruction count is another issue lower bound.
Neither number is a cycle prediction or a physical throughput measurement.

Static approval requires the same instruction multiset and a valid dependency
order. A declared bijective global register rename is allowed for internal
registers, with inputs, live-outs and scalar zero fixed. Duplicate instructions
are matched in their original occurrence order, conservatively. The graph does
not prove arbitrary local SSA renames or eliminate dead dependencies.

Changed arithmetic/instructions are labelled `rewrite` and get dynamic results.
They cannot receive the CLI's success status without a static permutation proof.
An unsafe permutation is rejected immediately with its violated resource edge.

Dynamic verification compares the host interpreter and **the actual local
pinned Ares profiler library's RSP engine**, including all 4 KiB DMEM, all GPRs,
all vector lanes, ACC48 and flags. Both must match each other; output and guard
bytes must match the existing `gemv_i4.c` and `student_v1_oracle.c` references.
Non-incumbents also retain the original live-out values. The Python interpreter
extends the SCO-191 final-word decoder; it does not replace a production runtime.

The bridge uses the original `build_t64/ares/libares.a`, disables recompilation,
and calls its instruction engine with initialized debugger nodes. It does not
modify, rebuild, or launch the shared Ares application. Provenance pins the
actual archive, bridge, sources, compiler argv, and reference-library hashes.
This is **HOST + EMULATOR** evidence, with no physical timing claim.

## Build and reproduce

Run from canonical Tensor64 main. Use a fresh output directory for each changed
engine build; do not replace a dylib already loaded by another suite process.

```sh
python3 codesign/rsp_superopt/verify/build_ares.py \
  --outdir /Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify

python3 codesign/rsp_superopt/verify/run_suite.py \
  --engine-dir /Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify \
  --outdir /Volumes/NVM/Tensor64-Private/rsp-equiv/T-22
```

The suite compiles both existing C references using native CPU flags and strict
FP options, runs 10,000 seeded random tiles plus 59 adversarial tiles on each
target, repeats each complete run, and checks identical deterministic reports.
It then runs the mutation gate. The build is for the detected local machine;
the recorded execution machine was Apple M2 Ultra / arm64 / Apple Clang 21.
The existing profiler archive retains its original build configuration.

Single candidate (JSON unsigned instruction words, with optional rename map):

```json
{"words": [1241514024], "rename": {"v": {"28": 31, "31": 28}}}
```

The illustrative word array above is not a complete kernel. Get the actual
baseline's complete words from `baseline.json` under `incumbent.words`.

```sh
codesign/rsp_superopt/verify/rsp_equiv candidate.json \
  --ares /Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify/ares_equiv.dylib \
  --references /Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify/references.dylib \
  --out candidate-result.json
```

Omit `candidate.json` to verify the incumbent. `--target run-opp1` or
`--target run-padded` selects Run. `--random-tiles N` permits smoke testing;
less than 10,000 random tiles cannot return success. Exit 0 means both layers
passed the required corpus; exit 1 means rejected, rewrite-only, or incomplete.
Unsupported instructions fail closed. Candidates must retain the final
backward branch and its delay slot; instruction words are relative to the loop.

Library use from the repository root:

```python
from codesign.rsp_superopt.verify import incumbent, dependencies, Ares, References, verify

t = incumbent("batch")
graph = dependencies(t)
result = verify(t, candidate_words, Ares(bridge_path), References(reference_path))
```

The Ares bridge owns global emulator state; use one caller per process.

## Tests and mutation contract

```sh
env ARES_EQUIV_LIBRARY=/Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify/ares_equiv.dylib \
  RSP_REFERENCE_LIBRARY=/Volumes/NVM/AI_Agent_Runtime/tmp/T-22-verify/references.dylib \
  python3 -m unittest discover -s codesign/rsp_superopt/verify -p test_equiv.py -v
```

Focused tests cover legal scheduling/renaming, rejected input/zero renames,
partial vector writes and selectors, flags, DMEM boundaries, taken/not-taken
delay slots, all ACC slices, ACC48 wrapping, and destination saturation/clamp
edges. Default activation tiles respect the kernel's signed16 ±8191 ABI,
int4 −8..7, Q15 scale 0..32767, and signed32 output bound. Synthetic ISA tests
cover saturation and wrapping that valid GEMV outputs intentionally avoid.

The gate generates 240 distinct, seeded wrong variants across dropped
saturating operations, changed ACC slices, address offsets (including literal
one-byte pointer errors), changed activation element selectors, reordered
dependent instructions, and flag clobbers. A dropped-clamp mutation deletes the
complete saturating arithmetic instruction, rather than claiming that removing
only saturation changes an in-range output. Every selected wrong variant must
have a byte/state counterexample replayable on **both** engines. Static
rejections cite the violated dependency; rewrites must fail execution/reference
or live-out comparison, not merely be labelled a rewrite.

The generator avoids known equivalent constant selectors and commutative
accumulator swaps. Early invalid mutation-set reports are preserved in the
private evidence directory; they are not reported as missed wrong kernels.
The final gate must have no misses or invalid witnesses. `mutation-report.json`
keeps hashes, sites, reasons and witness labels; the private full report includes
every instruction sequence. Recreate them with `mutations.mutants()` and the
recorded seed. No mutation's expected label is input to `verify()`.

Passing a finite corpus is strong reproducible test evidence, not a universal
equivalence theorem, pipeline-hazard proof, or permission to run a console.
This task uses no GPU, WRX80, SC64, console, or external network.
