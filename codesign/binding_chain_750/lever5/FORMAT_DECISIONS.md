# G3 GEMV: instruction pressure, formats, and measured limits

## Production integration, status

- The previously landed G3 staging overlay `benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S` contains the **exact T-23 w1 218-word** replacement inside `.Lbatch_inner_block`. Its `#else` body is line-for-line the canonical legacy body. `scripts/build_g3_stream_decoder_v1.py --g3-rsp-gemv-sched` opts in, `--g3-no-rsp-gemv-sched` now opts **out of the guarded physical-mode default**. Both opt-outs and opt-ins are mutually exclusive. The normal current guarded G3 build already defaults to **paired-centered**, so switching the legacy w1 arm does **not** improve the physical 783.779 ms/token baseline by itself.
- The best **exact and PI-byte-neutral** format is already in the production tree as `rsp_scaled_i4_paired.S` and `pack_paired_gemv.py`. Select with `--g3-rsp-gemv-paired`; force the legacy family for the w1 ABBA with `--g3-rsp-gemv-legacy`. The pinned 257-word production paired body differs from the validated 257-word T-23 prototype only in **13 explicit ABI register substitutions**. `audit_gemv.py` verifies every word and runs the actual production body through the pinned Ares and integer C references.
- No new lossy format replaces paired-centered. Increasing PI bytes by even 327,680 per token has a substantial floor cost and there is no host-quality gate for a different numeric contract. Higher theoretical VU reductions are therefore **proposals**, not replacements.

## Counted instructions per 2,048 MAC tile

Decoded executable RSP words including four repeated 512-MAC legacy iterations or two row pairs with four inner chunks each. One RSP vector instruction operates on eight 16-bit lanes, so **VU-op/MAC means machine instructions per scalar MAC**, not scalar lane operations. `LPV/LQV/SQV` are *vector-memory instructions issued by the scalar unit*, tabulated separately and not included in VU occupancy.

| Role | Legacy INT4 (4 × 512 MAC) | Centered row-pair INT4 | Derivation |
| --- | ---: | ---: | --- |
| INT4 unpack / sign extension VU | 384 (0.1875/MAC) | 128 (0.0625/MAC) | Legacy 48 `VAND` + 48 `VMUDL` / inner iteration; paired 128 `VAND`, no VMUDL in unpack loop |
| Dot-product VU | 256 (0.125/MAC) | 256 (0.125/MAC) | Legacy 4 × (4 `VMUDH` + 60 `VMADH`); paired 128 inner `VMADN` + 128 outer `VMACF` |
| Scale / epilogue / setup VU | 96 (0.046875/MAC) | 80 (0.0390625/MAC) | Residual VU opcodes including accumulator transfer, scale and rounding |
| **Total VU** | **736 (0.359375/MAC)** | **464 (0.2265625/MAC)** | **36.957% fewer** |
| Scalar-unit vector loads + stores | 80 (0.0390625/MAC) | 300 (0.146484375/MAC) | Paired shifts unpack pressure toward 268 `LPV`, plus 24 LQV + 8 SQV |
| Scalar-to-vector transfers | 16 | 8 | `MTC2`, distinct from vector loads |
| RSP Ares loop-body cycles | 823 baseline; 803 w1 | **514** | Ares/Pipe-profiled, not physical command timings |
| VU occupancy floor: VU instructions / Ares cycles | 89.4% baseline; **91.66% w1** | **90.27%** | Ares model utilization; excludes RSP DMA/setup and other overlays |

**Important:** Counting only `VMADH` would misreport 244 rather than 256 legacy dot instructions; `VMUDH` starts each lane chain. Other `VMADN/VMADM/VMUDL` opcodes are allocated to setup/epilogue rather than silently double-counted. The Ares paired result is 514 body cycles, 348 dual-issue slots and 13 reported stalls. The pinned standalone corpus passes 10,059 randomized/adversarial tiles and eight extreme-scale tiles; **production ABI** passes 10,067 tiles independently (`audit_gemv.py --tiles 10000`). Neither proves a physical cycle reduction.

## Format comparison and PI price

Original trained G3 profile is **13,786,880 PI bytes/token**, of which 13,598,720 are 4-bit matrix code bytes for 10 invoked layers. Physical PI busy-time floor in the brief is approximately **717 ms/token**. For every proposal, the floor scales with total bytes at unchanged PI throughput, `717 × candidate_bytes / 13,786,880`. Candidate cycles marked *hypothesis* are **research targets, not measured predictions**; they need a new actual instruction stream and Ares profile.

| Format / layout | 2 KiMAC body cycles | PI bytes/token | PI floor ms | Numeric contract / decision |
| --- | --- | ---: | ---: | --- |
| Original 4-bit, ordered group scale | **823 measured** | 13,786,880 | ~717.0 | Reference-exact, baseline |
| T-23 w1 pure reschedule | **803 measured** | 13,786,880 | ~717.0 | Same machine instructions, dependency-preserving permutation; use as control |
| **Pre-swizzled centered row-pair INT4** (two nibbles per source byte, LPV/VMADN) | **514 measured** | **13,786,880** | **~717.0** | **Exact**, already implemented behind paired flag; retain |
| Alternative byte-neutral nibble/row swizzle with direct `VMUDN/VMADN` and less `VAND` | **450–510 hypothesis** | 13,786,880 | ~717.0 | No proof that a legal lane-selection path eliminates masks. Needs assembler + full Ares accumulator/guard proof |
| Signed 8-bit, both row codes independently stored (no nibble masks) | **380–460 hypothesis** | 27,385,600 | ~1,424.2 | Can preserve INT4 values exactly when widening, but +707.2 ms PI makes full-model use noncompetitive |
| Signed INT8 codes for K only | **380–460 on converted K tiles, hypothesis** | 14,114,560 | ~734.0 | Exact if losslessly widening INT4 K; +17.0 ms floor, likely dwarfs a K-only speedup |
| Signed INT8 K+V only | **380–460 on converted K/V tiles, hypothesis** | 14,442,240 | ~751.1 | Exact if losslessly widening INT4; +34.1 ms floor and split kernels |
| Signed INT8 attention Q/K/V/O | **380–460 on converted tiles, hypothesis** | 17,063,680 | ~887.4 | Lossless widening possible, but +170.4 ms PI before faster arithmetic; genuine higher-precision INT8 needs new reference/quality gate |
| Accumulate numerators across groups, scale once | **440–510 hypothesis** | 13,786,880 | ~717.0 | **Not bit-exact**: grouped Q6 floors and per-group scales cannot simply be merged; demands quality checks |

The tempting 8-bit options improve the arithmetic loop at the expense of the **binding PI floor**. A mixed-precision exception requires **both** a measured full-token PI schedule with nonnegative slack and measurable model-quality benefit; do not infer quality from a single token. Centered row-pair retains source 4-bit values, row order, per-group scales, 48-bit accumulator behavior, and the exact negative floor/requantization contract, with no extra code bytes.

## Tick token sensitivity, not a physical speed claim

`tick_sensitivity.py` expanded 159,983 G3 events including 27,232 `rsp_scaled_i4_group` events. It scales only the calibrated legacy 608 CP0 ticks/group by the **Ares body** ratio (823→803 or 823→514), then replays unchanged dependencies with 61,984 other service events **unpriced and diagnostic-zeroed**. This is deliberately incomplete, not a certified physical prediction or calibration of the modified overlay.

| Counterfactual Tick mode | Partial replay ms | Delta to legacy, ms | Diagnostic RSP utilization | Diagnostic PI utilization |
| --- | ---: | ---: | ---: | ---: |
| Legacy 823 | 780.491 | 0 | 45.256% | 90.737% |
| w1 803 | 778.919 | **−1.572** | 44.228% | 90.921% |
| Paired 514 | 756.599 | **−23.892** | 29.178% | 93.603% |

These percentages are model occupancy, **not physical SP/RSP/PI busy measurements**. SP DMA has unpriced work and its displayed 0% in this diagnostic must **never** be interpreted as idle. The physical 783.779 ms/token and 395.9 ms/token GEMV span already include the paired format and are not a legacy starting point. The 717 ms/token PI floor leaves little headroom for single-lever GEMV gains and does not establish the requested 750 ms milestone.

## Follow-on experiment, if truly pursuing a new format

Only research the byte-neutral alternative first: generate 2-row × 64-column swizzled INT4 tiles retaining the same 1024-byte code payload, decode in native RSP `LPV/VMUDN/VMADN` and preserve per-row signed 48-bit accumulation, scaling and negative floor. Compare all DMEM, ACC48, vector registers, guards and C oracle over 10,059+8 tiles using pinned Ares; require strictly fewer than **464 VU instructions per 2,048 MAC** and fewer than **514 Ares body cycles**. If algebra changes, build a separate reference and run a held-out calibrated model-quality evaluation (token CRC changes are a signal, not a quality score). Only after that price PI and run a protected 128-token physical ABBA with the unchanged bank. Do **not** enable speculative formats or declare a console timing result from Ares.
