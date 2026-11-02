# Frozen Qwen3.8 full-head transport recovery, v1

2026-11-02. **CPU-only synthetic proof**, no Qwen model load, no GPU lease, no source text, no standing inference reservation. Tensor64 Lead SCO-396 owns any later full-model admission.

The original Qwen3.8-27B 248,320-output Q4 scoring sequence (SCO-301, 2026-10-31T17:21Z) failed after 11 valid complete rows, child exit 1, `ConnectionResetError 10054`. Its source/tokenizer mapping and 11 partial rows are preserved under `E:\Tensor64\sco301\run_qwen38_full_logit_20261031T1721Z_retry02`; original partial SHA256 `d3dbfd594cdab324e4f3b3dffca647f3c6f9acd871b3562291a08a640017a310`, host error SHA `6cf338227d8315628d1211653c4ef08478d26d36fee5628068e875d40ff84d53`. There was no explicit logged OOM, no spike in sampled VRAM, and the server log ended with ordinary slot timings. **These do not establish the cause** of connection reset.

## Predeclared transport design

- Isolate each live llama-server process to at most **four scored source rows**, then close and reopen within the **same supervisor-admitted physical GPU1 lease**, with model weight, tokenizer and prompt SHA pins checked on each lifecycle. This is a bounded defensive strategy, not a proof that the original failure was a server-lifetime problem.
- Each response must contain *every* original 248,320 logits-class entry exactly once, never a top-K-only score, never duplicated ID. Validate full-vector `logprob`, natural `-inf` for native masked output, raw mass within 0.001, FP64 full-vector normalization, explicit residual and native assistant EOS; output Ultra PAD1 must remain zero.
- Use **create-only** checkpoints and acceptance summary; when a child/server disconnects, preserve partial rows plus one failure receipt with failure type and count, and **never** create an accepted final report. Do not hide partial failures as success or overwrite source rows.
- Runtime admission wrapper remains responsible for per-GPU UUID, exclusive canonical CAS, existing PAUSE/driver/WHEA/SC64/host reservations, 6GiB post-load VRAM and temp/power. This CPU module does not request or modify any of those controls and does not itself launch GPU models.
- Original Qwen config EOS248044 versus model GGUF assistant-im-end248046 are two semantic source controls. Keep `248046`→Ultra EOS0 for answer-end in an assistant-answer continuation context and treat document-end `248044` only under the explicitly signed EOS policy. No unapproved model/head or vocab repair.
- No Qwen standing inference reservation: an actual bounded scoring run needs explicit task-scoped owner/Board decision, the current Lead/Training executor and the installed versioned supervisor. Codex weekly allowance exhausted; do not send automatic Codex heartbeats for this.
- Original train-role questions may be scored for internal teacher qualification only; never use C1/lockbox, research-only 27K corpus or previous partial rows as new student TRAIN inputs.

## Synthetic acceptance first

Implement reusable dependency-free deterministic full-logit parsing, a four-request/session coordinator with source hashes and create-only receipts, and a synthetic fake server implementing failure on the twelfth query if a server is left unbounded. Verify 16 logical requests complete using four session lifecycles, and a single-session attempt fails after 11 **without** final acceptance. Negative tests for truncated output, duplicate ID, native source PAD leak into Ultra PAD1, logprob mass gaps, unnormalized tail, row-repeat, wrong recorded source role, and corrupted response. Include an in-memory full 248,320-row class test to establish parsing correctness, but avoid 16 huge JSON HTTP payloads in the synthetic suite. No generated model source text, no paid inference, no private tokens.

Report only source code, mock receipt SHA and any actual model-output receipts after a supervised launch. Preserve original files and mock outputs until at least Nov30, no background spin/duplicate process launches.
