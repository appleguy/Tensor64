---
title: Logit-saving speed on the 4090 and 3090, and the Nemotron memory-gate question (protocol, written before any run)
summary: Two owner requests of 2026-10-25 about 1:53 and 1:57 PM PDT. Why Qwen 35B fits one 24 GB card and Nemotron 30B does not, what a 500 MiB gate would allow, and the fixed protocol for short top-k logit-saving speed runs per teacher per card. No number below is from a new run.
---
Written 2026-10-25 1:58 PM PDT by t64-codesign. Both requests are routed to wrx-lead (admits and runs GPU work) and t64-training (owns the cache writer and the fit gate) by peer mail sent 1:56 and 1:57 PM PDT. I run no GPU job and write nothing on the WRX80.

## Owner requests (exact)
1. "How does Qwen 35B fit but not Nemotron 30B? Can we try running it with the 500MB gate instead of 1.5GB?"
2. "Compare performance of saving logits from each top trainer, on 4090 and 3090. Do short runs to get an initial sense in between overclocking reboots."

## 1. Qwen 35B versus Nemotron 30B on one card
Source: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_fit/runtime.txt` (MEASURED-HOST, WRX80 GPU1, RTX 4090, 24,563 MiB; llama.cpp b11846 CUDA; 8,192 context, batch 512, flash attention, full-vocabulary logits, Q4_K_M files, one chunk; peak is the largest nvidia-smi reading at 1-second sampling).

| Teacher | Peak MiB | Free on the 24,563 MiB card | Free as recorded | Verdict at the 1,536 MiB gate |
|---|---:|---:|---:|---|
| Gemma 4 26B-A4B (lineage unproven) | 17,592 | 6,971 | 5,448 | pass |
| Qwen3.5-35B-A3B-Base | 21,220 | 3,343 | 1,820 (counted against 23,040) | pass |
| Nemotron-3.5-Lightning-30B-A3B | 23,886 | 677 | 677 | fail |

- **Parameter count is not the memory bill.** The bill is the weight file at this quantization, plus context state, plus compute buffers. Nemotron peaked 2,666 MiB above Qwen despite fewer total parameters. The split (file size, state, buffers) is unmeasured: the fit logs kept only the perplexity lines. Cause is a HYPOTHESIS: Nemotron's Q4_K_M file is bigger (more tensors kept at higher precision) and its hybrid layers carry extra state.
- **The recorded headroom bases differ.** Qwen's 1,820 MiB was counted against a 23,040 MiB usable figure, Nemotron's 677 MiB against the full 24,563 MiB. On the full-card basis Qwen has 3,343 MiB free. The verdicts do not change, but the table above is the comparable one.
- **A 500 MiB gate admits Nemotron by 177 MiB** on this measurement. Reasons for care: 1-second sampling can miss a short peak; about 170 MiB of the baseline is other use of GPU1; a crash mid-label restarts that label because the scorer writes no per-document receipts (plan note section 7). Reasons it may be easier than the probe: scoring windows are at most 1,024 bytes (about 300 tokens) against the 8,192-token probe, so context buffers should shrink (HYPOTHESIS until measured).
- **Ask to the GPU owners:** re-run the Nemotron fit probe at scoring-shaped context with finer sampling, keep llama.cpp's model, KV and compute buffer lines, and report peak and free MiB. If at least 500 MiB stays free, Nemotron scoring runs under the owner's exception (scoring only, no distillation). The gate itself is t64-training's; the exception is the owner's words above.

## 2. Logit-saving speed per teacher per card
**Reading (default, to be corrected if wrong):** "trainer" means teacher model (the landscape note calls teachers "trainer models"); "saving logits" means writing the top-k knowledge-distillation cache, as `experiments/teacher_transfer_v1/kd_cache_v1.py` does (teacher softmax projected onto student ids, top 32 as fp16 log-probabilities plus the tail mass).

**Route finding (read from the code, not run):** `kd_cache_v1.py` loads the teacher through `teacher_bpb.load_hf_causal_lm(model_dir, dtype, device)` on one device in bf16, fp16 or fp32. A 26B to 35B teacher does not fit a 24 GB card that way, so the large contenders need another route (llama.cpp full-logit path with top-k extraction, or the paged route of the old pilot). **Speeds from different routes are not comparable; every number carries its route label** (resident quantized, paged, HF dense).

**Fixed protocol (before any number):**
- Same window record, same k = 32, same student tokenizer on every card and teacher; a fixed small number of micro-batches (the writer's `--max-micro`), chosen once by t64-training.
- One run per teacher per card per boot. A run cut by a reboot is rerun, never extrapolated.
- Record per run: student tokens per second written, bytes per second written, peak VRAM, clock state (stock or the overclock setting), power draw, temperature, boot time, route label, model hash, writer commit, return code.
- Cards: the two RTX 4090 and the RTX 3090. GLM Flash is resident on the 3090 (about 21 GB); wrx-lead decides whether to unload it for a short run.
- Teachers: Qwen3.5-35B-A3B-Base, Gemma 4 26B-A4B (label UNVERIFIED LINEAGE; speed only), Nemotron-3.5-Lightning-30B-A3B (after the gate re-probe), and any small teacher t64-training names.
- Raw logs and receipts preserved with the numbers. Overclocked and stock results stay in separate columns.

## Agreed proxy (t64-training mail, stamped 14:03; my four additions sent back)
t64-training audited the writers: `teacher_bakeoff_v1.py` supports local HF NF4 and compressed NPZ top-32 raw teacher-vocabulary ids and log-probs. It does not implement the student-id projection, and its forward timer excludes NPZ serialization. Proposal accepted as a **throughput-only proxy**: the same fixed 8-KiB deterministic text across Qwen3.5-35B-A3B-Base, Gemma 4 26B-A4B-Base and Nemotron-30B; per run: teacher prediction rows per second, input bytes per second, separately timed NPZ save seconds and output MB per second, peak VRAM, end-to-end wall time, route and quantization, clock, power, temperature and boot time. No bits-per-byte ranking. It is a raw top-k proxy, not the production student cache, and it excludes the projection and student tokenization (ask: one separately timed projection pass on one teacher). Gemma: the local HF base directory (revision 24548b62, tokenizer sha 12bac982) lets the NF4 route record the base revision; the GGUF lineage doubt applies only to llama.cpp runs. Nemotron may need the llama.cpp route if no HF snapshot is staged; routes are labelled and never compared. t64-training asks WRX for admission and whether the 3090 can be used without interrupting Colibri (wrx-lead decides). Evidence destination: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/evidence/teacher_logit_write_benchmark_20261025/`.

## Result table (empty until the GPU owners report)
| Teacher | Route | Card | Clock state | Tokens/s | MB/s | Peak MiB | Receipt |
|---|---|---|---|---:|---:|---:|---|
| | | | | | | | |

## Status
Mail sent 1:56 PM (gate re-probe) and 1:57 PM PDT (speed runs) to wrx-lead and t64-training. No reply yet. Triggers are in the cursor.
