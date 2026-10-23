# Existing-runtime projection diagnostic

Checked2026-10-23PDT. Owner need: qualify Qwen3.8 teacher probabilities for the new KD preregistration on the original40 recorded microbatches. Host admission **MH-ADM-20261023-01** is diagnostic-only and in principle: Mac Host Lead controls staging/apply/restart/window; no live engine execution has occurred in this lane.

## Capability and upstream-first decision

This is a small adapter to the owner-selected installed MTPLX2.12.2, not a runtime/library replacement. Before implementing, codesign and the Web study inspected its actual scorer and API: generation.py `score_prompt_logprobs`, server/openai.py `_prompt_scoring_response`, and server/prefill_safety.py `score_prompt_with_memory_policy`. The formal upstream-first record is written here after that local source inspection/implementation; no claim that the latest upstream release was surveyed is made.

Native exact-token echo logprobs already satisfy the48-window BPB baseline. Native string-keyed top-logprobs do not preserve teacher IDs, and original numeric teacher topK would in general only bound, not exactly measure, the projected student distribution. An existing PyTorch alternative is `experiments/teacher_transfer_v1/kd_cache_v1.py`: full-softmax scatter and topK+tail are implemented, but the local original-teacher loader is not a qualified Flash-Next fit route. The pinned official Qwen4-Exp implementation is [Transformers5c65f7c](https://github.com/huggingface/transformers/blob/5c65f7c651a646bca8a6f85ae3cfa866ee6a606f/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py); architecture/logits support does not establish local weight/runtime fit. No new backend, service or package is selected.

Reuse the incumbent chunked scorer, on-device MLX operations, serving lock, prefill admission and pressure wrapper. A private default-off endpoint accepts only a host-hash-pinned sample batch and map spec, computes aggregate projection statistics, and returns no full rows. Exact medians are computed over all selected positions in one request, not combined from per-window medians. The final input/logit row is included, even though normal echo has no observed next target there. Normal echo/decode contracts remain unchanged.

This source adapter is replaceable: remove it when the bounded diagnostic is complete or if an upstream exact numeric projection hook provides the same mass/row contract. It adds no standing coordinator, model loader or autonomous worker. Recheck on a runtime source change or before reusing the diagnostic for another teacher. Package licensing remains the host-selected installed dependency's responsibility; no private vendor source is copied into this repository.

## Exact scope and CPU evidence

Patch base generation.py SHA `ce7945071209561a73d989ebe177154f82d1b4b08d3e3bb9b790fd2f036f6020`, server/openai.py SHA `42e602b9bcc7f2d8fdfd711c97202bcc963bfd92e973ef5d0528a375245dc2b9`. The generation source differs from the earlier archived m4 snapshot; this patch targets the installed version. Private `working/training_panel/distillation_tokenizer_20261022/projection_patch_20261023/` holds the unified patch, three modified/added source files, tests, base/post hashes, spec template and final raw run receipt. Adjacent deliverable manifest11/11PASS. Private vendor snapshots remain outsideGit.

Eight MLX CPU fixtures PASS1.150s, supervised3.13s/RC0, visiblewD:p4C. They cover normal echo parity/default-off, full-softmax many-to-one scatter against independent NumPy reference, excluded mass vs tail, final-row indexing, exact full-request medians, shape/nonfinite/empty/cancel stop, exception context cleanup, pinned requests and row bounds, and the exact new route with a mocked runtime/lock. Patch dry-run and apply on an offline base copy PASS; applied files byte-match the tested source. The tests accept an explicit staging source root so host validation cannot accidentally read only the original proposal files.

These tests do not establish GPU numerical/performance parity, actual model execution, PLE address parity, model quality or peak residency. No model/endpoint/restart was used. The real host sentinel remains necessary. Resource estimates (per-row vector/scatter plus bounded scalar lists) are recorded as estimates in the private README; host memory/window limits override the example spec.

## Remaining inputs and window

Training owns a corrected explicit map policy: exact shared EOS, excluded unshared specials/control tags and padded IDs, with hashes/metadata. Twelve added control tags have `special=false`; a tokenizer special flag alone is insufficient. WRX owns an unchanged export of the original40 record x/y_len/sha and actual y/left where available. Codesign then checks replay identity, canonical raw-byte prefix/logit indices, labels/BOS/left eligibility and constructs pinned sentinel/full request bodies. The template is intentionally unusable without these artifacts.

Mac Host Lead admitted one window after Tape6 write, estimated10:30AM PDT,<=60min, with Qwen queue paused by that lead. Exact start/memory limit are pending. Run one microbatch sentinel first; scale only if its alignment/finite/memory/rate evidence fits the remaining admitted window. Stop first mismatch/error/allocation failure, no retry or device/precision ladder. A2/GLM and GPU0 ownership remain independent. No teacher top-k mass, KD cache, student quality gain or full-run admission is claimed by this note.

## Actual replay input proposal

The40-record export subsequently arrived: ten-file manifestPASS, and codesign independently reproduced all40 microbatch hashes. Shape40×32×256,290,584 labelled positions; y/left are present. A proposed canonical window-reset preflight produces231,132 eligible labelled positions (79.5405%),1,271 eligible windows, max teacher prompt324. Nine windows have incomplete UTF8 at an edge and remain CE-only without repair/resampling. No labelled next-token adjacency mismatch was found. The student retains its recorded left context; this proposal does not append that extra history or future targets to teacher attention. Training approval of this exact diagnostic conditioning remains pending; these are not a frozen training/cache result.

Five CPU replay-plan fixturesPASS0.610s. Caching vocabulary-size lookup outside the token loop reduces full planning73.456→1.488s; cProfile attributes91% of the sampled original cost to that repeated lookup. Four mask/index/request artifacts remain byte-identical across this performance change. Private `conditioning_audit_20261023/replay_window_proposal` contains proposed sentinel/full bodies, masks/indices, result and raw receipt; parent REPLAY_PLAN_SHA256SUMS9/9PASS. This removes a data-export dependency without claiming the eventual diagnostic has run.

Training's corrected P1 projection map is also available and its four-file manifestPASS. It retains exact shared EOS, excludes all32 unshared added/control IDs (20special=true,12special=false) and the243 padded rows. Map SHA `3e895319596c64cf4f9103f4dc1dc12d657c6421152291bad7a0a7894ddac255`. New mass results must name that policy; historical map/results remain unchanged.

## Approved diagnostic context and final preparation — 09:12 PDT

Training approved the window-reset definition in f2b5beeb, with explicit alignment-selection bias, a later longer-context ablation, P1-only projection and position-stratified mass. The updated patch accepts paired student-position metadata and reports exact global statistics plus quantiles and separate aggregates for positions0–2,3–31,32+. On the unchanged40 records these groups contain3007/29064/199061 eligible labelled positions, summing231132. These are student positions, not teacher token indices. No target mass is measured for unaligned positions; the aligned subset may be easier.

Updated offline applied-source fixtures8PASS0.924s/RC0, visiblewD:p4G; replay fixtures5PASS0.617s, regeneration1.412s/RC0, visiblewD:p4H. Updated deliverable manifest12/12PASS and replay manifest11/11PASS supersede the earlier manifests above. Adding student-position metadata intentionally changes request-body hashes; masks/indices and counts are unchanged. Candidate spec binds P1 map and both bodies, with tight shape caps1271windows/231132rows/324tokens; max_wall_s=0 intentionally prevents use until the host sets its actual remaining window. No live installation/restart/inference occurred. Host review, memory/window binding and sentinel remain next.

## RESULT — host-executed 10:58–11:12 AM PDT (MEASURED-HOST-MAC; aggregate only)

MH-ADM-20261023-01 ran on the live installed MTPLX engine (Flash-Next Optimized-Speed snapshot 34ae535f, ctx 163,840, patch applied, qwen queue paused). Sentinel PASS (HTTP 200, 23.8 s, 32 windows, 6,476 rows). Full40 PASS (HTTP 200, 782 s, 1,271 windows, 241,731 teacher input tokens, 231,132 rows = position groups 3,007/29,064/199,061). Spec, P1 map (`3e895319…`) and both request hashes match the responses; copies with SHA256SUMS in Private `evidence_20261023/projection_diagnostic_20261023/`. Policy `shared-specials-v1`; scope is aligned labelled positions only (may favor easier positions).

| Full40 (n=231,132) | median | mean | q05 | q25 |
|---|---|---|---|---|
| projectable mass (kept after pads/controls) | 0.999999 | 0.99765 | 0.99891 | 0.99999 |
| conditional top-32 mass | **0.97297** | 0.92246 | 0.68519 | 0.89058 |
| conditional top-64 mass | 0.98477 | 0.95009 | 0.78795 | 0.93545 |
| tail beyond top-32 | 0.02703 | 0.07754 | 0.00012 | 0.0044 |

| Student position | rows | top-32 median / mean / q05 | top-64 median |
|---|---|---|---|
| 0–2 | 3,007 | 0.768 / 0.741 / 0.418 | 0.831 |
| 3–31 | 29,064 | 0.912 / 0.856 / 0.538 | 0.945 |
| 32+ | 199,061 | 0.978 / 0.935 / 0.730 | 0.988 |

Applying the training preregistration rule (k = 32 if the median conditional top-32 mass ≥ 0.90, else 64) to the global median gives **k = 32**. Caveats for the preregistration, owned by training: the global median is dominated by the 32+ group (86% of rows); positions 0–31 sit at or below the 0.90 line (median 0.768 and 0.912), and about a quarter of rows keep under 0.89 of the mass at k = 32, so a retained tail-mass term or a larger k for early positions is a design choice to state, not something this diagnostic decides. The discarded (pad/control) mass is tiny at the median but reaches 0.998 at a few positions (mean 0.00235); the schema reports it only as one combined pad+control figure plus the shared-EOS policy. No student-quality or KD result follows from this measurement.
