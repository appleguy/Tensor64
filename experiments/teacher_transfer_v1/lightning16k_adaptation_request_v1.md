# Lightning Base 16K adaptation request v1

**Status:** the requested IQ4_XS one-batch T1 mechanics step passed on WRX GPU0; see `/Volumes/NVM/Research/teacher-quant-frontier-20261027/stage2-t1-qitem-20261028053012/attempt04/RESULT.md`. This is not a multi-batch adaptation or quality result. A larger streamed-state T1 run remains open. **Dory is canceled** and is not an input or gate.

## Starting artifact

- Teacher: Nemotron-3.5-Lightning-30B-A3B **Base**, BF16 local source; config SHA-256 `a3827a0f5e311547b40943dc081e3ff2f8a277466e8c1a3df2291e8db8a7617c`; tokenizer SHA-256 `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`.
- Student tokenizer: Lightning-derived Global-mass 16K, SHA-256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`.
- Initializer: `/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage2_v1/global_mass_16k_v1/lightning-16k-vocab-swap.safetensors`, SHA-256 `4ff728d9afb7844247b720cbc756981dc25d6fd3cfe0904a8473f09fe80fdee9`. It contains the 16K embedding and untied output-head matrices. All 16,382 exact rows were copied and readback-checked bit-identically; special IDs 0 and 1 use deterministic per-table exact-row means. It contains no body weights and no token strings or corpus text.
- Row-level source/output hashes and complete initializer manifest are in the same private directory (`row-hashes.jsonl`, `manifest.json`).

## Quant choice and 4090 memory plan

The current measurements are native-Windows CUDA `HOST` results from the 4090 generation frontier, not training memory or N64 performance. On the synthetic 512-prompt / 128-generation benchmark, one-copy decode was 236.264/238.515 tok/s on GPU0/GPU1 for i1-IQ4_XS, and 227.381/226.372 tok/s for i1-Q4_1. Pair-run peak sampled VRAM was 17,519/17,689 MiB for IQ4_XS and 19,697/19,529 MiB for Q4_1, against the 21,504 MiB ceiling. Their two-copy aggregate decode rates were 474.778 and 453.752 tok/s (`ANALYTIC`, sum of the two concurrent card rates).

The only BF16-relative quality result is the eight-window pilot: BPB deltas were +0.005695 for IQ4_XS and -0.001038 for Q4_1, with mean KL 0.036781 and 0.030566 nats/token. These small-panel figures do not establish quant quality. Full 64-document candidate-only BPB was 0.843745 and 0.839730 respectively; no full-panel BF16 delta or KL exists. Q4_0's pilot delta was +0.045913, outside the stated 0.030 hypothesis.

**Recommendation:** the WRX method verdict selected professional i1-IQ4_XS for the first one-4090 attempt; retain Q4_1 as the quality challenger if its empirical training peak stays below 21,504 MiB. The completed one-batch mechanics run used only cached states and the output head; it does not measure simultaneous model-plus-training residency. Stop any run that exceeds the ceiling; do not infer fit from generation benchmarks alone. Use the second 4090 only for an independent, non-duplicative workload with its own lease.

Evidence source: `/Volumes/NVM/Research/teacher-quant-frontier-20261027/lightning-4090-frontier-20261028.md`. Preserve `UNCLEAN / owner-accepted residual risk` on all dataset comparisons.

## Proposed method ladder

1. **State-divergence diagnostic first.** On the train-only re-encoded mix, compare the frozen Base teacher's final hidden states when it receives native teacher IDs versus the selected 16K IDs at matching byte boundaries. Report aligned and unaligned positions separately, along with hidden-state cosine and norm error and the resulting next-token BPB. This is a diagnostic on training data only; it does not authorize training on evaluation windows.
2. **T1 cached-state head repair.** Freeze the backbone and input embeddings. Run the teacher on 16K student IDs, cache bounded batches of final states, and fit only the 16K output head (and its output scales if that implementation uses them) with next-student-token CE on the train-only mix. Do not hold the full cache in VRAM; the plan estimates 5,376 bytes per 16-bit hidden state, so stream bounded batches from NVM. Keep the cache, training recipe, and validation membership pinned before the run.
3. **T2 embedding repair.** Proceed only if T1 plus the diagnostic supports it. Recompute states with the 16K input embeddings trainable; the T1 cache is invalid after changing embeddings. First prove one-block forward/backward, finite gradients, correct parameter scope, and peak VRAM under the ceiling.
4. **Light backbone adaptation.** Consider only if T2 has a measured, reproducible held-out benefit that justifies the extra cost. Pin the trainable modules and adapter size, optimizer, data, and stop point before launching; no full-backbone update is proposed.

## Evaluation and stop conditions

- Compare each adapted candidate with the native Lightning Base teacher on identical byte-pinned windows using paired per-document shared-byte BPB. Keep full and currently-unflagged panels side by side, label every number `HOST`, and state the data-risk qualifier. The Stage A panel is not training data; locked and held-out panels never train.
- The proposed 0.030 BPB gap is a hypothesis for judging whether a transplanted teacher could be useful, not a frozen pass gate. Do not claim the quant is closer than BF16 from the candidate-only full-panel BPB values.
- Stop before training if the selected runtime or backward path is unsupported, if any GPU peak exceeds 21,504 MiB, if the training data cannot be shown to exclude evaluation windows, or if the pre-run state/gradient checks fail. After each method rung, stop escalation if paired held-out BPB does not improve against its pinned predecessor; preserve the run and report both panels.
- Do not start any student CE/KD production run from this request. The separate CE-only control remains unfrozen until owner selection.
