# Qwen3.8 bounded native full-head transport: executable CPU acceptance

**2026-11-02**. The original Qwen3.8-27B Q4 single-GPU native model answered four train-role prompts and produced **11 real 248,320-class full-logit rows**, then its 16-row scoring sequence **failed** with WinError10054. The original failed/partial source is preserved. This new work addresses one plausible reliability cause: long-lived model/server response transport when every row includes 248,320 JSON probability entries. **It does not prove the original connection reset was caused by server lifetime or repair the actual runtime.**

## Frozen implementation

Tensor64 commit `5e705e74`, `PLAN.md` SHA `62c75dd98771fe9bb01d0ced6241b536446da0454381d1a468454ff9db998f43`:

- `bounded_fullhead.py` is a **CPU-only reusable callback-based source-head checker**. Enforces all native 248,320 original entries, no duplicate IDs, full native probability normalization within 0.001 serialization tolerance, full before top-K, explicit native answer-end248046 → Ultra EOS0, zero Ultra PAD1, and retained source residual. It knows nothing about CUDA or the Paperclip GPU lease.
- Uses an injected server lifecycle callback to **stop after at most four requests/server session** (max8 by API contract), with source and prompt SHA pinning per row. A complete batch needs exactly-once ordered rows and a create-only accepted receipt. Any crash/timeout/connection reset preserves partial rows and writes a **FAILED_UNACCEPTED** receipt, never accepted output.
- `test_bounded_fullhead.py` injects an artificial 12th-request connection reset and negative full-vector edge cases, then proves 16 rows finish as **four four-row lifecycles**. A separate negative test fails after 11/16 and retains the partial rows without an acceptance marker. Includes **one actual full 248,320-class synthetic JSON head** parser test, not just a mocked 32-ID vocabulary. Other failures: duplicate IDs, truncated head, corrupt native mass, positive logprob, wrong source role, repeated source ID, PAD1 leak and EOS mismatch.
- Independent stdlib-only `verify_mock_receipts.py` rechecks all source/acceptance SHA chains, each of 16 ordered accepted rows, 11 failed partial rows, 15 negative/positive tests, and exactly four sessions of four rows. This was **executed on both authorized hosts**, with no model or GPU.

## Verified results

| Host | Executed test | Source-role | Result |
| --- | --- | --- | --- |
| Mac Pro M2 Ultra | 15 deterministic tests, 16 rows across 4 lifecycles, failure after 11 | Synthetic only | `QWEN_BOUNDED_MOCK_INDEPENDENT_OK`, receipt `3634aa9a43502368bfc0c3bfe2d364301d2446d561292d861974e2e2c4e8cf32` |
| WRX80 native Windows | Same 15 tests, same 16/4 success and 11 partial failure | Synthetic only | `QWEN_BOUNDED_MOCK_INDEPENDENT_OK`, receipt `f385c1bff6d6447addde82c15135fdb982f8b4d1384e691f9fa1f008e3967967` |

These small receipts differ in SHA because of platform text newline semantics; record counts and acceptance match. The synthetic Mac report is committed as `MOCK_TRANSPORT_TEST_REPORT.json`. Neither run accessed model weights, C1 inputs, source prompts or GPU devices.

## Actual model admission still needed

The original failed WRX host job (2026-10-31 17:21Z) had 11 valid full native rows, mean Qwen residual 1.1827e-5, median projected top32 0.993758 on those rows, no explicit logged CUDA allocation errors, and exit1. Its original source file and exit SHA are documented in the existing SCO-396 Paperclip document `tensor64-qwen38-partial-recovery-20261102`, Tensor64 commit `5a74fa20`. **Do not count those 11 as a successful 16-row teacher-scoring experiment.**

This module is **not wired into a model launcher yet**. SCO-396 Lead / SCO-414 Training should integrate it into the actual installed versioned supervisor so the same admitted physical GPU1 CAS lease owns all transient server lifecycles. Before any model load require a fresh live occupancy check, SC64/PAUSE, NVIDIA events/WHEA, temperature/power, host RAM, and **≥6 GiB VRAM free after loading**. Keep GPU0 DeepSeek and GPU2 independent; do not create a Qwen standing inference reservation or change original model. Source/Training and user/Board scope policies still apply. Stage real 16-row TRAIN-scoring data only with exact source pins and strict original source roles; no C1/lockbox, no rights promotion, no student training. Real acceptance requires all 16 output rows, exact tokenizer/assistant-EOS/embedded GGUF check, sampler consistency, lease receipt, stable lifespan and measured end-to-end accepted targets/sec.

**Decision:** Qwen3.8 has a credible Q4 generation route, a promising *partial* 248K full-logit sample and now a tested transport primitive. It remains **behind LFM2.5-8B for operational soft-label KD** until the complete actual supervised scorer succeeds. Preserve all artifacts through at least 2026-11-30; no retries without a versioned implementation/source-state change.
