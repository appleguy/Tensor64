# SOL5 RSP pipeline and streamed knowledge FFN

## Summary

**In progress.** The baseline is Gemini's committed SOL4 library, opt5/opt6; its kernels and bit-exact arithmetic are reused. No new physical measurement is claimed yet. Active Engram changes in the shared decoder are preserved; the SOL5 measurement harness uses explicitly pinned committed inputs.

**MEASURED-PHYS, existing evidence:** opt5/opt6 totals are 451.684/452.582 ms/token. The apparent activation-quantization saving mostly moves into the fused `norm` stage: quant falls 13.509 ms while norm rises 11.077 ms. Unattributed time grows from 0.680 to 3.810 ms/token. Fused-call setup and scale handoff currently sit outside stage timers; these will be included and the fused stage identified explicitly. The previous quant column cannot be interpreted as a standalone speedup.

Next: full-context physical baseline, GEMV/head throughput, fixed-point RSP softmax, then the streamed-FFN overlap experiment. Full-context results must retain exact host token/logit-CRC parity. Approximate kernels require a separate bounded contract and parity gate.

The streamed cases will use one FFN of width 2048, one of width 4096, and two unshared FFNs of width 4096, respectively, to cover the requested approximate byte budgets while respecting the specified width range (ANALYTIC configuration). Each console session must upload and capture under one lock, remain within 20 minutes, poll AUX, and leave no staged-ROM handoff. No GPU, training queue or Mac inference run is part of this task.

## Current cursor

- Lane H. Main-only upstream guard passed through native Moshi. Base reviewed: committed `8e73370` (SOL4 opt6); unit began at `902132a`.
- Luna xhigh workers hit the usage limit before producing completed code. Root is doing the critical implementation and integration.
- Owned paths: `benchmarks/n64/sol5_pipeline_v1/`, SOL5-specific scripts/experiment files and this note. Existing dirty Engram decoder/exporter/guard paths belong to another worker; do not stage or overwrite them.
- Existing E2E builder selects the duplicated resident-block overlays rather than the library paths. They are byte-identical at the pinned baseline, but SOL5 must select `benchmarks/n64/kernels/` explicitly so later library changes are actually measured.
- New full-context harness polls AUX during prefill as well as decode/idle, corrects the conservative context-length check, and emits explicit stage-sum/unattributed accounting alongside the v1 E2E stage rows.
- Next: finish the pinned-input build/reference gate, run the full-context baseline in one upload/capture session, then proceed in the owner's amended order.

## Bounded SOL4 review — ANALYTIC interpretation of physical counters

The raw all-prompt averages, rather than one prompt's stage values, give:

| MEASURED-PHYS, ms/token | opt5 | opt6 | Difference |
|---|---:|---:|---:|
| Total | 451.684 | 452.582 | +0.898 |
| Norm, including fused quant in opt6 | 10.639 | 21.716 | +11.077 |
| Remaining standalone quant | 32.465 | 18.956 | −13.509 |
| Sum of reported stages | 451.005 | 448.773 | −2.232 |
| Total minus stage sum | 0.680 | 3.810 | +3.130 |

Moving fused-call setup and scale handoff inside `norm` fixes attribution without changing numerical arithmetic. It does not demonstrate a real execution saving. The fused implementation still writes and rereads `y_out`; its nullable-scratch path recomputes the normalized values. Any later RSP fusion must measure conversions, metadata handling, cache maintenance and dispatch inside the declared scope.

## Physical results

Pending. Do not substitute the existing short-context measurements for a full hot-KV run. No `SOL5_DONE` marker exists until the requested implementation, validation and physical measurements are complete.
