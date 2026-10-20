# Neural Composer: RSPQ command-size correction and multi-seed event study

Date: 2026-10-20. Starting source commit: \`581c86b\`.
Evidence labels: SOURCE-CODE-DERIVED, HOST-TEST, HOST-TRAIN,
ARES-PARTIAL. **No physical N64 composer measurements**.

## Root-cause isolation

The composer RSPQ overlay declared \`RSPQ_DefineCommand ... 16\` for a
\`rspq_write(overlay, 0, input, weights, output)\` call containing **three
argument words**. The installed libdragon's
\`mips64-elf/include/rspq.h\`, \`_rspq_write1\` macro and the documented
\`rspq_write\` command format store argument 0 in the lower 24 bits of
the **first** command word. Therefore the actual payload is **12 bytes**,
not 16. The diagnostic variant similarly declared 8 bytes for one
argument when it needs **4 bytes**.

The queue parser advances using the descriptor size, so an oversized
descriptor can skip the next queued syncpoint command. This is an
identified source-level correctness defect and explains the observed
overlay-body-executed/fence-not-reached condition. Both descriptors
have been corrected, with a regression test pinning their sizes.

Before the correction, the Ares-only evidence showed:
- The no-overlay-command RSPQ syncpoint ran 16/16 trials; numerical
  outputs intentionally mismatched 128/128 because GEMV was skipped.
  This is a **control**, not a neural kernel pass.
- The return-only custom overlay persisted guest stage 6 and, in a
  later instrumented run, wrote a unique \`0x4e433031\` marker into its
  own DMEM output region at \`0x6b0\`. Independent CPU SRAM read
  recovered that marker, proving that custom command **entry occurred**.
- A bounded guest snapshot read \`SP_STATUS=0x3003\` (halted/broke with
  queue-buffer flags) and \`SP_PC=0x18\`, consistent with the queue's
  idle/wakeup path, while the expected syncpoint remained incomplete.
- Changing 16->8 bytes without accounting for the packed first argument
  still stalled: 8 bytes was also oversized for one argument.

After correction, dedicated guest ROMs recompiled and linked, but
the first corrected full-GEMV Ares attempts did not persist \`.ram\`
when stopped via SIGTERM. Those attempts are **inconclusive**. The
production RSP GEMV physical deployment gate stays **closed** until a
fully persisted independent 16/16 numerical result is obtained.

### Independent numerical evidence upgraded

\`guest_numeric_main.c\` now emits \`T64RSPT2\` with the entire 16-case ×
8-output signed32 matrix at SRAM offset 128 (512 data bytes). The
receipt has a checksum over its 640-byte structured region. The
pure-Python \`guest_verify.py\` independently recomputes each of the
128 dot products from deterministic signed-INT8 inputs, checks exact
signed32 equality, full buffer length, geometry, CRC-style FNV
checksum, and the guest's mismatch report.

Older \`T64RSPT1\` receipts remain readable as **guest self-check
only** (\`independently_checked=false\`), and are insufficient for the
new acceptance gate. Deliberately corrupted v2 outputs are rejected
even if the payload checksum is recomputed.

Private emulator ROMs, logs, SRAM, and result JSON:
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/\`.

## Controlled event-GRU data diversity

Private CPU-only research on rights-unverified NES-MDB T64S sources;
nothing copied into Git. Same 16 long-song-eligible validation songs,
same fixed-seed 48-frame, 384-frame and 768-frame evaluation windows.
Two train cohorts (first 32 and first 128 eligible long songs).
Three independent model seeds (1996, 2003, 2010), each trained for 192
optimizer updates, two GRU layers, width 64, approximately 95K
parameters. Mean and sample SD over three seeds:

| Window | 32-song NLL (mean ± SD) | 128-song NLL (mean ± SD) |
|---|---:|---:|
| 2 seconds | 1.45093 ± 0.02163 | **1.39658 ± 0.00178** |
| 8 bars (16 seconds) | 1.93247 ± 0.03636 | **1.74849 ± 0.00786** |
| 16 bars (32 seconds) | 1.53675 ± 0.01847 | **1.45415 ± 0.01440** |

The 128-song vs 32-song comparison improves **every one of the three
seeds at all three windows**. These descriptive differences are not a
claim of unbiased population-level improvement: one deterministic
32/128 subset pair, fixed validation corpus and three seeds only.

One additional controlled experiment at seed 1996 with the 128-song
cohort and 768 optimizer steps reported NLL **1.38359** (2 seconds),
**1.70782** (8 bars), **1.43144** (16 bars), improving versus that
cohort's 192-step run (1.39453, 1.75611, 1.44565). Thus increasing
training steps becomes more useful with greater training diversity,
although a complete training-budget/seed sweep is still needed.

Output:
\`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/multiseed_20261020/\`.
Scripts: \`multi_seed_pilot.py\`, \`long_form_pilot.py\`.
All files remain private and research-only-unverified.

## Safety and next gate

- Physical SummerCart64 remained locked by another active Tensor64
  hardware owner; no console upload, power operation, audio capture,
  or physical performance claim occurred here.
- Next: obtain a persisted corrected \`T64RSPT2\` result, exact
  **16 trials / 128 independently recomputed outputs / zero mismatches**.
  Failure or missing SRAM is not approval.
- Once explicitly released by Lane H, run **S0 audio-only RSP0** ROM
  under the SC64 session manager with early crash recovery and
  independently captured stereo audio; check true underruns rather
  than service-time counters. Progress to CPU S4/S8/S16/S24 only after
  S0 passes. Use the RSP1 variant only after the independent guest gate.
- Continue matching data subsets and seeds, add music-form metrics and
  real blinded listening ratings. No subjective-quality inference from
  teacher-forced NLL or automated pitch statistics alone.
