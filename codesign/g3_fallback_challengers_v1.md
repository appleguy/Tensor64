# G3 fallback challengers v1

**Status:** CPU-only design and arithmetic. No candidate was trained, exported, or run on an N64. Candidate high-water and latency values below are estimates, not deployment qualification. The owner's context target is 256 hot tokens; the ctx128 case is an explicit departure requiring an owner decision before adoption.

## Recommendation and ranking

Use **C256 first if G3 fails**. It has the largest modeled RDRAM margin, remains below the strict tier even when the speculative legacy-table retirement credit is removed, and removes MoE routing and Engram lookup from the target build. This is the most direct shape to train, export, and time before the Nov 30, 2026 deadline. Its held-out answer quality is unknown, so it is a first experiment rather than a selected model.

Ranks below put ctx256 cases first, as requested. Memory is the analytical ledger with the legacy resident 8K table retired; the table sensitivity immediately below shows why that fit is conditional. Signed latency margin is `1,000 ms − estimate`: positive passes the G3 latency threshold. The latency ranges are planning brackets, not confidence intervals.

| Rank | Case | Full graph parameters | Estimated RDRAM HWM | Margin to strict / stretch | Latency screen (ms/token) | Margin to 1,000 ms | Raw cartridge payload |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | C256 dense F512, Engram off | 24,969,216 | 5,181,592 B | +2,415,888 / +3,175,636 B | 427.663–827.141 | +172.859 to +572.337 ms | 13,230,211 B |
| 2 | A256 owner-target reference | 932,674,944 | 7,523,048 B | +74,432 / +834,180 B | 956.513–1,010.818 | −10.818 to +43.487 ms | 64,721,283 B |
| 3 | B256 tied rank128 | 924,286,336 | 7,525,340 B | +72,140 / +831,888 B | 957.069–1,011.374 | −11.374 to +42.931 ms | 60,264,835 B |

**A128 requested challenger (exploratory, not ranked as an owner-target case):** 932,674,944 parameters, 7,153,128 B HWM, +444,352 B to strict and +1,204,100 B to stretch. Its latency screen reuses A256's same-body proxy because the calculator omits attention-score/value MACs and there is no context-specific timing trace. A128 is not an adoption recommendation until the owner decides whether its context policy meets the prompt and G1(a) need.

The A/B high-water estimates depend on retiring the legacy resident 8K dense table (2,113,536 B). Without that credit, `t64calc ledger` gives A256 **9,636,584 B** and B256 **9,638,876 B**, each above physical 8,388,608 B. C256 without that credit is **7,295,128 B**, still 302,352 B below strict. The ledger also borrows the measured P3p−P1 router/layout delta and a partial Engram working-set allowance; neither is an exact allocation inventory for these candidate builds. No row in this document certifies physical fit.

### Evidence used for the latency screen

- **A/B comparison:** physical A2 P3p hold was 956.499 ms/token for the nearby G5L2 top-1 MoE shape; the separate CDB3 real-Engram fast-PI capture was 835.50 ms/token. The A/B bracket starts at the P3p hold result, charges the 16K rank128 streamed-B PI service (54.305 ms) as fully serial for its upper end, and includes the row/input service. This is a conservative service envelope, not an e2e prediction of how the lower-MAC factor head will overlap. The P3p build was not this 16K student-tokenizer export.
- **C comparison:** the lower screen is its calculator PI service (427.663 ms) because it exceeds the calculator RSP service (256.908 ms). The upper comparator is the prior 16K/r128 dense F1344 SIM result of 827.127 ms/token; it is a larger-FFN proxy, not a fitted F512 result. Width changes can alter scheduling and cache behavior, so the bracket is not guaranteed to contain physical C256 latency.
- **Rates:** G3's 1,000 ms/token line corresponds to 1 committed token/s. The owner target of 1–1.5 tok/s corresponds to 1,000–666.667 ms/token; the 2.0 tok/s stretch goal is 500 ms/token. None of A/B's estimates establishes even 1 tok/s with the streamed head serialized, and C's estimate does not establish 1.5 tok/s.

## Shared target and response budget

All cases use d512, 16,384 student IDs, two loops over the shared body, and shared-loop KV. A and B use the champion-shaped G5L2 MoE body: shared gated FFN F704, ten F640 experts per physical layer, top-1 routing, and Engram-v2 for A/B. C uses ten dense shared-loop layers with gated FFN F512 and Engram off. All use a rank128 factor output head. A and C use separate 16K input embeddings; B reuses the output factors for input with `E[t] = B[t,:]A`.

Use the student tokenizer of record: native English-only generation at 16,384 IDs, byte fallback for input, with Markdown, thinking, and control tokens permitted. Do not substitute the frozen Ultra16K tokenizer. Static encoder/decoder assets are 418,691 B in the raw payload subtotal (including the optional hash index); the conservative encoder scratch estimate is 171,960 B for a 2,048-byte prompt, before alignment, extra arrays, and framing. The tokenizer asset sizes and scratch formula are in [the study-v2 tokenizer audit](../missions/headrank-english-tokenizer-20261103/study-v2/DECISION.md).

The owner's answer budget is 24–64 final student tokens plus up to 30 reasoning tokens, or 54–94 committed output tokens per ordinary turn. Stories may use up to 96 final tokens plus 30 reasoning tokens, or 126 committed tokens. Add prompt tokens to each output budget; reasoning counts as committed output. At a 256-token hot context, a 128-token G1(a) response fits only with prompts of at most 128 tokens unless a sliding policy is used. A128 cannot retain a prompt and then commit 128 output tokens in a fixed 128-token window. A ring/sliding KV with a reset between each of the five prompts can produce the required token count only if prompt eviction/truncation is accepted; it does not prove the full prompt remains available. This needs an owner decision for A128.

## Candidate definitions

### A128 — champion, context reduction only

Keep the champion's rank128 untied head, separate input table, F704/F640 top-1 body, Engram-v2, tokenizer, and two-loop execution. Reduce the active KV window to 128 and model a four-step undo journal. These are the only architecture/runtime budget reductions. The 4-step journal is an explicit proposal scaled from the audit's 5,440 B per staged step; the audit establishes an 8-step 43,520 B example, not that journal capacity must scale with context. Confirm journal ownership and rollback semantics in the real runtime.

A128 is below both RDRAM thresholds in the retirement-credit ledger but still needs the owner's context decision. Fixed-context G1(a) fails the `prompt + 128 output <= 128` arithmetic; ring/sliding plus reset is a candidate policy, not accepted behavior. Train/evaluate a 128-position variant only if it remains useful after that policy decision.

### A256 — owner-target reference for A

Same weights, tokenizer, and runtime assumptions as A128 with 256 active KV positions and the 8-step journal example. It is the primary A comparison because it matches the owner target. It is a reference point, not an extra complexity reduction. Its analytical strict margin is only 74,432 B and depends on successful retirement of the old table.

### B256 — genuinely tied rank128 factors

Keep the matched MoE/Engram body, context256, and tokenizer, but use one rank128 factor pair for both output and input: `E[t] = B[t,:]A`. This removes the separate 16K input table (4,456,448 B in the chosen row-packed input ABI) from cartridge payload and graph parameters. It adds 65,536 input-projection MACs/token. The tiled output B requires an input-row gather: two 8×64 tiles at 258 B each, provisionally 516 B of transient staging. Real DMA alignment and cache ownership remain unspecified.

Tying is not obtained by making an independent A transpose and requantizing it: an 8×64 scale tile becomes a 64×8 tile, and ordinary retiling/requantization changes values. A compatible transpose kernel must preserve the original quantized tensor and specify input accumulation, scaling, rounding, and parity. There is no deployed N64 tied-input path in the cited audit. The 516 B gather buffer and 2,048 B FP32 output scratch are analytical provisions, not measured allocations.

### C256 — compact dense, shared-loop, Engram off

Use d512, F512 dense gated FFN, ten physical layers shared over two loops, 16K student tokenizer, separate input table, rank128 factor output, and no experts/router/Engram. Its estimated HWM is 5,181,592 B with the table-retirement credit and 7,295,128 B without it. The no-credit estimate has a 302,352 B strict-tier margin before any unpriced candidate code/allocator growth; preserve at least that margin during export review. This arm has no physical F512 build or measured answer quality yet.

## Parameters, INT4 payload, and cartridge accounting

**Parameter counts.** The calculated A/B projection subtotal excludes the large Engram lookup table; the full A/B graph count below is inferred from the existing 933,219,840-parameter rank192 readiness graph, less the documented 544,896-parameter rank192-to-rank128 head delta. B then removes the 8,388,608-parameter separate input table. C has no Engram table. The graph count is not a new training receipt.

| Case | Projection parameters from dimensions | Full graph parameters | Notes |
|---|---:|---:|---|
| A128 / A256 | 126,797,824 | 932,674,944 | Full graph includes the existing Engram lookup-table parameters; separate input table and untied rank128 head. |
| B256 | 118,409,216 | 924,286,336 | Tied rank128 factors remove the separate input table; Engram table count inherited from A. |
| C256 | 24,969,216 | 24,969,216 | Dense F512 body, separate input table, rank128 head, no router or Engram. |

Parameter reproduction with `t64calc` (the CLI counts projections only; attention score/value MACs are excluded):

```text
go -C tools/t64calc run . macs 512 128 16384 128 10 704 640  # A unique body + one expert/layer + head: 29,360,128
go -C tools/t64calc run . macs 512 0 0 0 10 0 640             # F640 plus attention with KV=0: 15,073,280
go -C tools/t64calc run . macs 512 0 0 0 10 0                 # attention-only subtraction: 5,242,880
go -C tools/t64calc run . macs 512 0 16384 0 0 0             # separate input table: 8,388,608
go -C tools/t64calc run . macs 512 0 10 0 0 0                # router matrix per layer: 5,120
go -C tools/t64calc run . macs 512 0 1024 0 0 0              # Engram projection: 524,288
go -C tools/t64calc run . macs 512 128 16384 128 10 512       # C unique body + head: 16,580,608
```

The A/B full graph adjustment uses `933,219,840 − 544,896 = 932,674,944`; B then uses `932,674,944 − 8,388,608 = 924,286,336`. The readiness graph and head delta are reported in [READINESS_RESULTS.md](../missions/headrank-english-tokenizer-20261103/study-v2/qualification/READINESS_RESULTS.md) and [DECISION.md](../missions/headrank-english-tokenizer-20261103/study-v2/DECISION.md). The first seven projection terms above sum to 126,797,824 for A and 118,409,216 for B; C is 16,580,608 + 8,388,608.

Raw cartridge payload excludes ROM headers, alignment gaps, reader windows, and final image placement. The input table for A/C is explicitly **row-packed**: 256 B INT4 codes plus eight 2-byte scales per token row, 272 B/row, 4,456,448 B total. This costs 229,376 B more than the tiled 4,227,072 B input table but gives the budgeted 272 B input-row stage. B has no separate input table.

Packed INT4 family bytes use the study's 8×64 tile format: `matrix_bytes(rows,cols) = rows*cols/2 + 2*(rows/8)*(cols/64)` for these divisible shapes. The family expressions are: attention `10×(2×matrix_bytes(512,512)+2×matrix_bytes(128,512))`; F704 `10×(2×matrix_bytes(704,512)+matrix_bytes(512,704))`; F640 experts `10×10×(2×matrix_bytes(640,512)+matrix_bytes(512,640))`; F512 `10×3×matrix_bytes(512,512)`; rank head `matrix_bytes(128,512)+matrix_bytes(16384,128)`; Engram projection `matrix_bytes(1024,512)`. A/C input bytes use `16384×272`. The FP32 router is `10×10×512×4`. These expressions yield the per-family `ANALYTIC` byte rows below; `t64calc ledger` sums the explicit rows.

| Packed family / asset | A128 / A256 | B256 | C256 | Evidence class |
|---|---:|---:|---:|---|
| Attention Q/O/K/V INT4, 10 layers | 3,302,400 B | 3,302,400 B | 3,302,400 B | ANALYTIC |
| Shared gated FFN INT4, F704 or F512 | 5,448,960 B | 5,448,960 B | 3,962,880 B | ANALYTIC |
| Ten F640 expert banks/layer INT4 | 49,536,000 B | 49,536,000 B | — | ANALYTIC |
| Rank128 output factors INT4 | 1,089,792 B | 1,089,792 B | 1,089,792 B | ANALYTIC |
| Separate 16K input table INT4, row-packed | 4,456,448 B | — | 4,456,448 B | ANALYTIC |
| FP32 router matrices, 10 layers | 204,800 B | 204,800 B | — | PHYS shape / ANALYTIC bytes |
| Engram fused projection INT4, 1024×512 | 264,192 B | 264,192 B | — | ANALYTIC |
| Native English16K tokenizer static assets | 418,691 B | 418,691 B | 418,691 B | ANALYTIC source inventory |
| **Raw cartridge payload total** | **64,721,283 B** | **60,264,835 B** | **13,230,211 B** | **ANALYTIC `ledger`** |

For A/B, the Engram lookup-table scenario is separately 433,698,816 B packed15 on SD, not a cartridge or RDRAM allocation. Do not add that entire SD table to the cartridge subtotal. The table sizing and transfer design still need a target path. For B, transpose/gather correctness is unresolved even though the shared factors reduce payload.

Cartridge ledger input rows are the table above; reproduce each total by writing its non-dash rows as `[{"name":"…","bytes":N,"class":"ANALYTIC"}, …]` and running:

```text
go -C tools/t64calc run . ledger /tmp/a_rom.json
go -C tools/t64calc run . ledger /tmp/b_rom.json
go -C tools/t64calc run . ledger /tmp/c_rom.json
```

## RDRAM high-water ledger

The measured P1/D anchors include their existing runtime, code, stack, KV/scales, output allocations, and legacy resident 8K table. The rows below replace that legacy table only where explicitly credited. At 16K, the output allocations are 65,536 B float32 logits + 65,536 B int32 Q6 results + 65,536 B raw RSP output + 128 B guards + 1,024 B rank128 factor intermediate = **197,760 B**. The baseline already contains the 8K output state; the ledger adds the 65,536 B growth from logits/Q6 and the factor intermediate. The C256 stream-slot reduction uses `dense_layer_bytes(f)=338432+774*f` from [`capacity.py`](event_sim/capacity.py): three live slots give `3×774×(1344−512)=1,931,904 B` (ANALYTIC). `t64calc` reproduces the standalone output buffer sum:

```text
go -C tools/t64calc run . ledger /tmp/output16k.json
```

where `output16k.json` is:

```json
[
  {"name":"float32 logits 4V at V=16384","bytes":65536,"class":"ANALYTIC"},
  {"name":"int32 Q6 results 4V at V=16384","bytes":65536,"class":"ANALYTIC"},
  {"name":"raw RSP output max(65536,4V)","bytes":65536,"class":"ANALYTIC"},
  {"name":"RSP output guards","bytes":128,"class":"ANALYTIC"},
  {"name":"rank128 factor intermediate 8r","bytes":1024,"class":"ANALYTIC"}
]
```

The RDRAM HWM ledger uses these exact row inputs (all byte counts):

| Row | Class | A128 | A256 | B256 | C256 |
|---|---|---:|---:|---:|---:|
| Physical P1 G5L2 ctx128 high-water anchor (code/runtime/stack, old 8K table/output state) | PHYS | 7,924,104 | 7,924,104 | 7,924,104 | — |
| Physical dense D G5L2 ctx128 high-water anchor | PHYS | — | — | — | 7,932,624 |
| Engram-v2 working-set allowance | ANALYTIC | 189,440 | 189,440 | 189,440 | — |
| Reduce three live dense FFN stream slots F1344→F512 | ANALYTIC | — | — | — | −1,931,904 |
| Retire superseded resident 8K dense input/output table | ANALYTIC, conditional | −2,113,536 | −2,113,536 | −2,113,536 | −2,113,536 |
| Proposed row-packed 16K input-row stage (A/C) | ANALYTIC | 272 | 272 | — | 272 |
| Resident A plus two 128-row B output-head windows | ANALYTIC | 49,536 | 49,536 | 49,536 | 49,536 |
| P3p−P1 real-router/layout high-water delta | PHYS difference, conditional | 228,632 | 228,632 | 228,632 | — |
| 16K logits/Q6 growth over 8K; raw buffer and guards already present | ANALYTIC | 65,536 | 65,536 | 65,536 | 65,536 |
| Rank128 factor intermediate | ANALYTIC | 1,024 | 1,024 | 1,024 | 1,024 |
| Tied-input 512-value FP32 scratch | ANALYTIC | — | — | 2,048 | — |
| Tied-input B row gather, two 8×64 tiles at 258 B each | ANALYTIC | — | — | 516 | — |
| Tokenizer encoder scratch, 2,048-byte prompt | ANALYTIC | 171,960 | 171,960 | 171,960 | 171,960 |
| Transaction journal, 8 steps (A128 uses proposed 4-step half) | ANALYTIC | 21,760 | 43,520 | 43,520 | 43,520 |
| One 640×480×16 framebuffer scenario | ANALYTIC | 614,400 | 614,400 | 614,400 | 614,400 |
| ctx256 K/V+scale increment over ctx128 | ANALYTIC | — | 348,160 | 348,160 | 348,160 |
| **Total from `t64calc ledger`** | **ANALYTIC estimate** | **7,153,128** | **7,523,048** | **7,525,340** | **5,181,592** |

These totals include the ctx128 committed K/V+scale allocation of 348,160 B in the physical anchor; ctx256 therefore totals 696,320 B. The 189,440 B Engram allowance is provisional and does not establish the full Engram lifetime. The one-framebuffer row is a scenario because target display allocations are not reconciled. The code/stack number is the measured anchor's code/stack, not the delta from a new candidate ELF. The router/layout delta is measured P3p−P1 and may not transfer exactly. Alignment, allocator fragmentation, asynchronous DMA lifetime, and a final linked map remain open.

For each HWM column, serialize its non-dash row entries above as JSON objects with `name`, `bytes`, and `class`; then run `go -C tools/t64calc run . ledger /tmp/<case>_hwm.json`. For A128, use the A256 rows with no ctx256 increment and the 21,760 B four-step journal. To reproduce the no-retirement sensitivity, set the retirement row to zero. The calculator margins to the 7,597,480 B strict tier and 8,357,228 B stretch tier are shown in the ranking table. Physical RDRAM capacity is 8,388,608 B, leaving only 31,380 B above stretch.

## MACs/token and service arithmetic

`t64calc macs` returns projection MACs only; its source explicitly excludes attention score/value MACs. The values below also omit tokenizer, CPU routing, Engram lookup, softmax/normalization, and other runtime work, so they are not total decoder MACs.

```text
go -C tools/t64calc run . macs 512 128 16384 128 20 704 640  # A projection work: 56,557,568 MAC/token
go -C tools/t64calc run . macs 512 128 0 128 0 0              # B tied-input increment: 65,536 MAC/token
go -C tools/t64calc run . macs 512 128 16384 128 20 512       # C projection work: 30,998,528 MAC/token
go -C tools/t64calc run . pi 14762000 19.46                    # A body/head plus 272 B input row: 0.758582 s service
go -C tools/t64calc run . pi 14762244 19.46                    # B plus 516 B input gather: 0.758595 s service
go -C tools/t64calc run . pi 8322320 19.46                     # C body/head plus 272 B input row: 0.427663 s service
go -C tools/t64calc run . pi 1056768 19.46                     # full streamed B rank128 head: 0.054305 s service
go -C tools/t64calc run . rsp 56557568 120.66                  # A RSP service: 0.468735 s
go -C tools/t64calc run . rsp 65536 120.66                     # B tied-input increment: 0.000543 s
go -C tools/t64calc run . rsp 30998528 120.66                  # C RSP service: 0.256908 s
```

The G5L2 fast-PI anchor is 19.46 MB/s and the measured RSP GEMV service rate is 120.66 MMAC/s. PI and RSP can overlap; do not add their full service times as if serialized. The latency envelopes above use them as components and preserve uncertainty from unmodeled schedule and 16K output handling.

## Training and evaluation plan (nothing launched)

Run every planned variant on the same student tokenizer, original-byte corpus partition, optimizer/QAT/export contract, and frozen evaluation sets. No lockbox data enters training. Keep resulting artifacts labelled UNCLEAN until the existing data policy authorizes a clean claim.

| Variant | Training positions | Seeds | Planned full-run wall time on one leased 4090 |
|---|---:|---|---:|
| A128 | 128 | 1996, 2027 | ~1.54 h/seed; ~3.09 h for both |
| A256 reference | 256 | 1996, 2027 | ~1.54 h/seed; ~3.09 h for both |
| B256 | 256 | 1996, 2027 | ~1.54 h/seed; ~3.09 h for both |
| C256 | 256 | 1996, 2027 | ~1.54 h/seed; ~3.09 h for both |

This is a planning estimate, not measured candidate throughput: use a 1B-token matched budget per seed and the existing long-queue estimate of 180,000 tokens/s on one RTX4090, which gives 1.5432 h/seed. Two seeds are 3.0864 h per variant; all four variants sequentially are 12.3457 GPU-hours before compilation, checkpointing, and evaluation. A prior champion-shaped GPU readiness pair completed only four finite updates per arm in 95.313 seconds; it is not a full-run calibration. The cited queue estimate and readiness limits are in [the long-run plan](../experiments/t64_quality/queue_long_v2_append_wave23_exposure.json) and [READINESS_RESULTS.md](../missions/headrank-english-tokenizer-20261103/study-v2/qualification/READINESS_RESULTS.md). Freeze the 1B token budget and recipe before any actual run; this design task launches none.

## Proposed promotion rule — not owner-approved

Promote a challenger only after all gates pass together:

- It fits either the strict or approved stretch tier in a built, measured full RDRAM map with code, stack, KV/scales, journal, output buffers, tokenizer scratch, display, allocator margin, and concurrent DMA lifetimes accounted for.
- It is at least 10% faster end-to-end than the 256-context incumbent on matched prompts, including prompt encoding, committed generation, tokenizer decode, output handling, and synchronization.
- Held-out NLL regression is no more than 0.02 nats/token and 4-choice accuracy loss is no more than 1 percentage point.
- It passes G1(a): five prompts each with at least 128 committed output tokens plus their prompt, with reasoning/control tokens counted as committed output.
- It passes G1(b) on the frozen convention panel; answers stop at EOS, with persona and factuality scored separately.

This rule is proposed, not owner-approved. A128 additionally requires the owner decision on its 128-token context and prompt-eviction policy before adoption.

## Source and reproducibility notes

- Packing, buffer, KV, journal, Engram, and tokenizer assumptions: [MEMORY_AUDIT.md](../missions/headrank-english-tokenizer-20261103/study-v2/MEMORY_AUDIT.md) and [DECISION.md](../missions/headrank-english-tokenizer-20261103/study-v2/DECISION.md).
- Physical A2 P1/P3p and dense-D measurements: [2026-10-22 A2 physical results](../docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md). P1/P3p high-water and timing numbers are PHYS; the P3p−P1 attribution is a conditional sensitivity.
- Fast-PI CDB3 result and thresholds: [ULTRA_DECISION_LEDGER.md](../docs/research_notes/ULTRA_DECISION_LEDGER.md), entry dated 2026-10-22 15:2x PDT; values are PHYS/policy.
- G3 rule and deadline: Tensor64 vision v1 §I-1/2 and G3 (line 374); owner context/rate target from `/Volumes/NVM/Vision/OWNER_VISION.md` line 11.
- Calculator sources: `tools/t64calc/README.md`, `tools/t64calc/main.go`, and `tools/t64calc` `consts`, `macs`, `pi`, `rsp`, and `ledger` subcommands.

All modeled values are ANALYTIC unless explicitly marked PHYS or SIM. Historical measurements and prior simulations are comparators, not measurements of these candidate exports.
