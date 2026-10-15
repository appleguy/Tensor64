# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**In progress.** The baseline is Gemini's committed SOL4 library, opt5/opt6; its kernels and bit-exact arithmetic are reused. No new physical measurement is claimed yet. Active Engram changes in the shared decoder are preserved; the SOL5 measurement harness uses explicitly pinned committed inputs.

**MEASURED-PHYS, existing evidence:** opt5/opt6 totals are 451.684/452.582 ms/token. The apparent activation-quantization saving mostly moves into the fused `norm` stage: quant falls 13.509 ms while norm rises 11.077 ms. Unattributed time grows from 0.680 to 3.810 ms/token. Fused-call setup, scale handoff, step-embedding addition and attention residuals are now included in explicit timer scopes. These attribution changes preserve the numerical arithmetic. The previous quant column cannot be interpreted as a standalone speedup.

Next: full-context physical baseline, GEMV/head throughput, fixed-point RSP softmax, then the streamed-FFN overlap experiment. Full-context results must retain exact host token/logit-CRC parity. Approximate kernels require a separate bounded contract and parity gate.

The streamed cases will use one FFN of width 2048, one of width 4096, and two unshared FFNs of width 4096, respectively, to cover the requested approximate byte budgets while respecting the specified width range (ANALYTIC configuration). Each console session must upload and capture under one lock, remain within 20 minutes, poll AUX, and leave no staged-ROM handoff. No GPU, training queue or Mac inference run is part of this task.

## Current cursor

- Lane H. Main-only upstream guard passed through native Moshi. Base reviewed: committed `8e73370` (SOL4 opt6); unit began at `902132a`.
- Luna xhigh workers initially hit the usage limit. After the reset, a read-only GEMV ISA reviewer and separate softmax/norm-quant workers resumed; root owns the critical pipeline code and all integration/physical operations.
- Owned paths: `benchmarks/n64/sol5_pipeline_v1/`, SOL5-specific scripts/experiment files and this note. Existing dirty Engram decoder/exporter/guard paths belong to another worker; do not stage or overwrite them.
- Existing E2E builder selects the duplicated resident-block overlays rather than the library paths. They are byte-identical at the pinned baseline, but SOL5 must select `benchmarks/n64/kernels/` explicitly so later library changes are actually measured.
- New full-context harness polls AUX during prefill as well as decode/idle, corrects the conservative context-length check, and emits explicit stage-sum/unattributed accounting alongside the v1 E2E stage rows.
- Implementation checkpoint `d9c82f5`: full-context harness, builder and strict verifier. Five 128-token host oracle cases passed, using the unmodified committed CPU core. Inputs repeat the locked prompt prefixes; this is a timing/correctness fixture, not a language-quality evaluation.
- Ready full-context artifact: private `hardware/sol5_pipeline_20261015/full128_build4/`, ROM SHA256 `9ac43c86168a146abc72f7df8fb1e36c07422a37f6991baf7e0e812515c48f5f`. This supersedes the earlier build with incomplete vector-loop accounting.
- First physical session `full128_run1` ended before upload: SC64 returned command completion but no AUX echo; nothing was staged. Lock released after 4.49 seconds (host session receipt, not N64 timing). Operator availability for a Reset inside the next upload/capture session is pending. Do not run a staged-capture continuation.
- Pipeline candidate built privately at `pipeline_build5/`: IMEM 3648 / DMEM 3504 bytes (ANALYTIC linker sizes); preserves original command ABI and Q6 tile-floor contract. Scalar tests exhaust low words at signed-high boundaries and sample real INT4 tile accumulation. Independent SGI-ISA review found no arithmetic defect; physical canaries remain pending. ROM SHA256 `bee1182dd3eb36b778682a285fa1cbbcd2f1eb0fc402b979f0e1234877de3b6e`.
- Host verification: two fixed-product arithmetic tests and seven strict-verifier mutation tests pass (HOST checks, not physical measurements). The new pipeline retains integer accumulators across column groups, double-buffers SP DMA, preloads the next packed vectors after their last uses, and uses an exact two-instruction scale product. In-order dual-issue benefit remains a physical question.
- Next: operator-present full-context baseline upload/Reset/capture under one lock, then pipeline measurement, fixed softmax and streamed FFN in the amended order. Continue independent code/host checks while the console step is pending.

## Bounded SOL4 review — ANALYTIC interpretation of physical counters

The raw all-prompt averages, rather than one prompt's stage values, give:

| MEASURED-PHYS, ms/token | opt5 | opt6 | Difference |
|---|---:|---:|---:|
| Total | 451.684 | 452.582 | +0.898 |
| Norm, including fused quant in opt6 | 10.639 | 21.716 | +11.077 |
| Remaining standalone quant | 32.465 | 18.956 | −13.509 |
| Sum of reported stages | 451.005 | 448.773 | −2.232 |
| Total minus stage sum | 0.680 | 3.810 | +3.130 |

Moving fused-call setup and scale handoff inside `norm` fixes attribution without changing numerical arithmetic. Two other real vector loops were outside all stage scopes: per-pass step-embedding addition and the attention residual. SOL5 attributes them to `embed` and `act` and records that contract explicitly. The old unaccounted delta cannot be causally assigned to struct setup alone; changed cache/code behavior and those untimed loops require measurement. This accounting fix does not demonstrate a real execution saving.

The fused implementation still writes and rereads `y_out`; its nullable-scratch path recomputes the normalized values. Fusion removes a max-scan pass, not every intermediate store. Any later RSP fusion must measure conversions, metadata handling, cache maintenance and dispatch inside the declared scope.

## Physical results

Pending. Do not substitute the existing short-context measurements for a full hot-KV run. No `SOL5_DONE` marker exists until the requested implementation, validation and physical measurements are complete.
