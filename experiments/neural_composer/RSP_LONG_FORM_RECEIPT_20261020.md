# Neural Composer: RSP queue isolation and long-form music cohort (2026-10-20)

**Source starting point:** \`2c7a172\`. **Evidence classes:** HOST-BUILD, HOST-TEST, HOST-TRAIN, ARES-PARTIAL. **No console/audio physical evidence.**

## Console ownership

Lane H's live W7 runner held \`/tmp/tensor64-sc64-supervisor.lock\` during this increment. All SummerCart64 access, power operations, N64 ROM uploads, hardware audio captures and external physical timings were deliberately skipped. Other agents' work and GPU jobs were not modified.

## RSP test progress: still not a full guest pass

The real custom RSP overlay is an 8-output x 64-input signed INT8 GEMV using sign-extended INT16 DMA staging and VMUDH/VMADH/VSAR.

To distinguish its subsystems, \`nc_rsp_i8_run\` was factored into two clean operations, \`nc_rsp_i8_submit\` and \`nc_rsp_i8_wait\`. The guest ROM saves typed SRAM checkpoints **after submission, before the wait** (stage 6), and after successful wait (stage 7). The numerical checkpoint remains separate: \`T64RSPT1\` requires 16 completed cases, 128 signed32 output values and zero mismatches. Additional diagnostic permutations:

- \`NC_KERNEL_STAGE=0\`: full DMA and vector calculation.
- \`NC_KERNEL_STAGE=1\`: return-only overlay, no DMA or vector math.
- \`NC_SUBMIT_SKIP_COMMAND=1\`: enqueue only a syncpoint, no overlay command, to test baseline RSPQ synchronization. No numerical correctness is claimed for this variant.

Both full and return-only microcode assemble/link. Guest ROM output identities and captures stay outside Git at \`/Volumes/NVM/Tensor64-Private/working/neural_composer_guest_20261020/\`.

Ares v148 facts:

- Before this increment, a persisted \`T64RSPST\` **stage 5** established overlay registration but not the first completion.
- Return-only \`NC_KERNEL_STAGE=1\`, Ares run \`phase_return_20261020\` persisted a **32 KiB** SRAM image with \`T64RSPST\` **stage 6**, after submission and before completion. This excludes the custom kernel's DMA/vector instructions from this *specific observed stall*. It does **not** prove a causal bug in RSPQ itself: queue dispatch, fence behavior and emulator behavior remain possibilities.
- Skip-dispatch control \`phase_skip_dispatch_20261020\` had **no persisted SRAM file** on SIGTERM. It is **inconclusive**, not a positive or negative result.
- Full-kernel run \`phase_full_20261020\` is separately recorded in its raw result. Lack of a fully verified \`T64RSPT1\` guest record is a **hard block** on physical RSP testing.
- Ares persistence is inconsistent under non-GUI SIGTERM; an absent \`.ram\` is *not* a benchmark or an inference that the guest did not execute.

No RSP-enabled Neural Composer ROM shall be deployed to physical console until a fully completed guest numerical result passes the strict verifier. The S0 audio-only ROM does not require this new RSP custom overlay, but still requires exclusive console coordination and independent audio capture.

## Long-form music pilot: real data, matched windows

The new \`long_form_pilot.py\` runs in a bounded, low-priority, CPU-only PyTorch environment against private rights-uncleared NES-MDB derivatives. It evaluates the same baseline and neural candidate on 2-second, 8-bar and 16-bar held-out windows; 24 Hz and 120 BPM imply 48 frames/bar. The script selects the first 32 training and first 16 validation **songs long enough for 16-bar windows**. This changes the eligible cohort relative to the original 48-frame short-song pilot, so **do not compare NLL across cohorts as an architecture delta**. Seeds 1996/1997 (short), 1998 (8 bar), 1999 (16 bar), and training budget 192 vs 768 optimizer steps.

| Cohort window | Scored note targets | Markov2 NLL | Hold/change NLL | GRU64 192-step NLL | GRU64 768-step NLL |
|---|---:|---:|---:|---:|---:|
| 2 seconds | 9,024 | 2.06433 | 1.66540 | **1.43750** | 1.54150 |
| 8 bars (16 s) | 12,256 | 2.49651 | 2.20584 | **1.89586** | 1.96578 |
| 16 bars (32 s) | 24,544 | 2.18070 | 1.73180 | **1.51560** | 1.56040 |

The GRU's changed-pitch NLL is 3.3540 (192 updates) vs 3.6192 (768) on eight bars, and 3.1196 vs 3.3666 on 16 bars. These are **teacher-forced likelihood scores**, not tests of a 16-bar autoregressive continuation's coherence. The 768-update decline may be overfitting or poor optimization; the data do not establish which.

Private **32-second stereo WAVs** A/B/C were generated from Markov2, hold/change counts and the 95K-parameter event GRU, with per-file SHA-256, pitch diversity, note-change rates and a blinded ratings sheet. No listener preferences have yet been collected. Audio derived from NES-MDB is research-only-unverified and was *not* committed.

Private result: \`/Volumes/NVM/Tensor64-Private/working/neural_composer_data_20261020/long_form_20261020/private_manifest.json\`.

## Follow-up tests

1. Identify why return-only overlay never advances beyond stage 6 in Ares; obtain a persisted no-command syncpoint control. Investigate RSPQ command-size/offset/return discipline, interrupts and emulator persistence separately. Never relabel incomplete Ares execution as verified guest correctness.
2. Only after guest proof, coordinate with Lane H. First S0 audio-only playback with independently captured stereo audio, no new neural RSP overlay.
3. On accepted S0, progressively run CPU INT8 S4/S8/S16/S24 controls. Require strict no-underrun evidence before the fully proven RSP overlay.
4. Improve the neural model's training data diversity and schedule, compare multiple seeds on the **same** long-song cohort, train with change-focused objectives and explicit phrase coherence tests. Do not claim listener quality from frame-level NLL.

All rights and evidence provenance remain unchanged from \`EVENT_RSP_GUEST_RECEIPT_20261020.md\`.
