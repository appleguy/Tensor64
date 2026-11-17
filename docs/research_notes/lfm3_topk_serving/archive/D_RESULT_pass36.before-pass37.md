Incomplete: pass 36, W680 RTX3090 top-32 scorer report added (S210); next M2 final Web review and integration.

## Ranked recommendation
1. For teacher-selected dynamic top-K on W680/Windows, use the merged llama.cpp C API scorer `experiments/g2b_sft_design/posttrain/llama_prefill_topk.py`: per-input-row logits, independent-doc sequence batching, torch logsumexp/top-K. The t64-teacher-score lead reports LFM3 Q5_K_M top-32 at 6,896 tok/s (40.3 h/1B) on W680/RTX3090; linked Beads comments `a2e96046` + lane-landing `b59a0018` say the scorer run covered 2,000 D640-mix docs. This is a reported measured rate; raw command/repeats/settings are missing. Validate row alignment, BOS/terminal distribution and document-local conv state.
2. For known student/candidate IDs only, vLLM v0.33 `prompt_logprob_token_ids` gathers row-specific candidate logits in one prefill; it does not discover teacher top-K. Gate all vLLM prompt scoring on pinned-build LFM3 alignment and request-order invariance.
3. SGLang exposes prompt top-logprobs, but exclude concurrent corpus use until #36938/#36939 is fixed and regression-tested; its standard output is normalized log-probabilities. ExLlamaV3 supports LFM3 but lacks a surfaced optimized all-position top-K endpoint; TensorRT-LLM core lacks named LFM3 support; no validated LFM3 hybrid torch/FlashAttention scorer surfaced.

## Throughput and fidelity
- RTX3090 / W680: 6,896 tok/s is the integration lead’s reported LFM3 Q5_K_M top-32 scorer rate (2,000-doc corpus; S210), not independently reproducible from the note. The ~21.7K tok/s RTX3090 value remains a separate method-poor vanilla-prefill report, not scorer speed. RTX3070 and RTX4090 same-workload top-K rates remain unmeasured; do not extrapolate or substitute decode estimates.
- Context only: RTX 3090 Ti llama.cpp Q8_0 pp512 20,648.61 tok/s is an uncontrolled neighboring-SKU report; upstream RTX 5090 BF16 pp512 36,417.22 is reproducible but a different card and not top-K extraction.
- Use BF16/FP16 or Q8 as fidelity baseline; Q6/Q4 require per-position teacher top-K overlap/recall and score-error testing against BF16. Existing reports measure top-1/KL proxies, not top-K set fidelity.
- llama.cpp PP component command: `llama-bench -m /path/to/LFM3-1.7B-Q8_0.gguf -p 512 -n 128 -r 5 -ngl 99 -fa on`. Actual scorer should tokenize/pack independent sequences with explicit offsets, request logits on each scored input row, prefill, reduce top-K, verify against serial reference, and report tokenization, transfer, projection, reduction and end-to-end rates separately. This is a benchmark outline, not a tested top-K command.

## Evidence and completion state
- Local corpus: 212 public source URLs + 1 internal Beads record (S210), 265 search rows in `docs/research_notes/lfm3_topk_serving/`; read `FINALIZE_LOCAL_REVIEW.md`, `RESULT.md`, `SOURCES.tsv`, `SEARCHES.tsv`, and `sources/S210.md` first.
- Tensor64 commits: `771da2f6` (lane RESULT delivery) and `620336ed` (RTX3090 top-K rate/S210); result and synthesis updates are committed in `/Volumes/NVM/AI_Coding_Projects/Tensor64`.
- Search saturation: R55, R56 and R57 each ran at least five distinct queries and found no new relevant target-card prefill/top-K candidate. M1 draft was sent and its four-turn reply reviewed/integrated (run `6afbd7b4-e718-83e8-9462-e0b7b0b9a2e5`).
- M2 final Extra High round has not run; its same-thread `FOLLOWUP.md`/Web-run write and final Beads/Agent Mail integration remain outstanding. Existing integration target is t-train.25 / t64-teacher-score; no final handoff is claimed. No GPU jobs or spending.
- Resume: run M2 in the same M1 thread via the FIFO, review its actual reply and gaps, then send the final t64-teacher-score integration handoff. Native goal remains active.

Next-difficulty: 4.0 — M2 same-thread Web review and final integration remain; RTX3070/4090 same-script rates and top-K quant recall are still unknown.
