**Independent Senior Review — GLM-5.3 Flash Maya-L (xhigh), read-only, 2026-10-31**
Source: `EVIDENCE_PACKET_v1.md` only; SHA-256 verified `4b0af354…96d6` (matches packet header). Labels: **PHYS** console observation, **HOST** host-side work/inspection, **SIM** simulator output, **ANALYTIC** arithmetic under stated assumptions, **ADVICE** my judgment. All pointers cite packet section headings. Packet excerpts marked "[excerpt trimmed]" are treated as missing evidence.

---

## 1. Top five ranked critical-path decisions

The packet's own audit states no trained, useful candidate combines context + complete layout + exact deployed arithmetic + sustained physical rate ("Sol xhigh critical path", Dependency graph). The critical path runs through that four-way combination; my ranking orders the cheapest discriminating experiments.

**R1 — Close the numerical-ABI bridge before any hardware timing. (HOST→ADVICE)**
- Experiment: run the N1-style isolated CPU harness (synthetic weights, then trained) comparing reference vs packed paths per stage: routes, margins, rank-head ties, loop-KV sharing, Engram-v2 hash history, free-running token IDs.
- Directional signal: dynamic-route max logit delta falls from **0.49472** toward the fixed-route reference **~0.01018**, and route changes fall from 3/1,110 to 0 (numbers from "Dependency graph", edge E4).
- Stop bound (quality): abort/fix if any free-running token ID diverges on public fixtures or delta > 0.01-class persists after one fix cycle; time stop: one agent-day (per Sol's estimate pattern). Risk: silently "fixing" routes to match a wrong reference.
- Evidence: "Sol candidate tasks — N1"; E4. Owner: Tensor64 Training (SCO-302/301 liaison). Confidence: high that it is prerequisite (0.8); medium that one cycle suffices (0.5).

**R2 — Produce the one missing artifact: a source-pinned deployment manifest. (HOST)**
- Experiment: extend `export_tile_bits_v1.py` (already does tile/row packing + CPU packed-parity) to emit `tensor64-deployment-layout-v1`: champion SHA `e86cfa93…` bound to actual cartridge/RDRAM offsets, linker sections, and runtime lifetimes incl. SC64/save/64DD regions.
- Directional signal: every byte of RDRAM ≤ 7,597,480 and of ROM ≤ 66,977,792 is attributed with lifetime; zero "placeholder" regions.
- Stop bound (byte): manifest rejected if any region is placeholder (current synthetic ELF has code/data/bss/stack/heap/framebuffer/tokenizer/activations/Engram/PI/head/SD placeholders — "Synthetic MIPS layout"). Risk: inventing offsets (prior rejections show the discipline).
- Evidence: "Actual exporter missing" (scoped negative finding); "Required next output" (binding spec itself trimmed from packet — negative evidence). Owner: SCO-303/SCO-133. Confidence: 0.9 this is the single blocking artifact.

**R3 — Close the ≥20,976 B strict-fit gap without sacrificing context. (ANALYTIC/ADVICE)**
- Experiment: ledger exercise on the context-128/streamed-head/single-bank scenario: identify 20,976 B of removable or overlappable allocation, then reconcile all "new or overlapping allocations."
- Directional signal: scenario total moves 7,618,456 → ≤ 7,597,480 with each removal independently justified.
- Stop bound (byte): strict 7,597,480 B (not physical 8,388,608; not stretch 8,357,228). Hard stop: do **not** cut context 256→128 permanently to fit — the ledger itself says don't freeze tokenizer or sacrifice context on this estimate.
- Evidence: "Strict RDRAM ledger" (2026-10-31); "Bounds that should drive decisions". Owner: SCO-303. Confidence: 0.85.

**R4 — Measure individual PI and SP service times before believing any token/s projection. (PHYS proposal)**
- Experiment: two-buffer RDRAM scheme (next-block PI ‖ current-block SP/RSP), Astra's smallest defensible design; log per-stage times, not just makespan, at M=1.
- Directional signal: streamed-head needs **14,795,024 B moved per output token**; at the recorded loaded-fast-PI sensitivity point 18.545 MB/s that is 0.797790 s PI-only (packet table, "Bounds that should drive decisions") — plausible ≥1 tok/s only if SP+CPU+Engram+head fit in the remaining ~0.2 s. At 14.76 MB/s, 1.002373 s leaves ~nothing. So the signal is: measured concurrent PI+SP makespan < 1.0 s at M=1 with correct outputs.
- Stop bound (time): no production schedule until per-stage times exist; hard stop: two full weight buffers in DMEM at M=8 (Astra's explicit anti-pattern).
- Evidence: "Astra xhigh overlap SCO-155" §1–2; MEASURED/PHYS points: SP ~306 MB/s @1 KiB, ~375.8 @4 KiB; PI 64 KiB rung ~583k Count ticks. Owner: SCO-292/296. Confidence: 0.6 that 2-buffer overlap clears 1 tok/s; high (0.9) that it is the next necessary measurement.

**R5 — Fix tick calibration, then take one honest end-to-end token/s point. (PHYS)**
- Experiment: recalibrate the tick→time conversion until independent worst residual ≤ a few % (current **32.4732% = FAIL**, "Invariants"), then run the integrated candidate on console once, reporting committed (post-verification) tokens/s.
- Directional signal: residual falls monotonically; then any tok/s number at all (none exists today — upload failed permission-denied, park restored).
- Stop bound (quality/time): no rate claim from Q6 medians (12,474 ticks M=1 A-shared etc.) — those are diagnostic windows over 32×512 tiles, "not token times"; hard stop: no rate claim until R1–R3 pass.
- Evidence: "Invariants"; "New Q6 result, bounded precisely" (256 samples, zero errors, cross-boot hash maps identical — a real asset, but NOT_REGISTERABLE). Owner: SCO-292. Confidence: 0.9 no rate claim is currently supportable.

---

## 2. Strongest objections to 16K MoE + Engram + rank-128, and alternatives

Objections (all traceable to packet):
1. **Fit is unproven at every context**: 8/8 scenario totals exceed strict (E2, ANALYTIC); best cell is +20,976 B before unresolved allocations; the 256-token resident variant exceeds even physical capacity (9,551,768 > 8,388,608 by 1,163,160 B, ANALYTIC).
2. **Arithmetic identity is unproven**: the only full-model check shows 3/1,110 route changes and 0.49472 max dynamic-route logit delta vs 0.01018 fixed-route (E4, HOST) — an unexplained 50× gap.
3. **No complete runtime read/write interval map** of the trained export exists (E3), and the manifest search found none ("Actual exporter missing", scoped negative).
4. **Complexity is paid on the critical path**: top-1 routed experts × 10/layer, Engram-v2 hash history, rank-128 untied head, and loop-KV sharing each add state that the journal/rollback prototype does not yet transact (ring primitive excludes routes, gates, Engram history, logits, EOS — "N4 joint K/V coordinator").

Alternatives, honestly: the champion **already includes** shared-loop KV and (in the best cell) streaming of the rank-128 head — so "dense/shared-loop/streaming" is not a clean fork; the packet provides **no** dense-vs-MoE quality comparison at matched bytes/MACs (negative evidence; `capacity.py` is explicitly a dense geometry estimate, not a linker map). The strongest defensible alternative is the packet's own: **context-128 streamed-head single-bank**, i.e., the same architecture with aggressive streaming — not a model swap. Swapping architecture now would discard the pinned teacher-match chain (freeze packet SHA `7e1086dd…`, match plan `9665c493…`) for an unquantified fit gain. **ADVICE**: keep the champion; make streaming, not architecture, absorb the pressure.

---

## 3. Strict allocation and token-latency account (no invented fit)

What the packet supports (ANALYTIC, context-128/streamed-head/single-bank anchor, 7,618,456 B):

| Block | Bytes | Source heading |
|---|---:|---|
| Committed KV (20 rings × 128 rows × 136 B) | 348,160 | "Synthetic MIPS layout" |
| Speculative staged journal | 21,760 | same (placeholder) |
| Rollback (copied-undo) | 21,760 | same (placeholder) |
| Journal metadata | 8,192 | same (placeholder) |
| Core stream + expert + everything else | 7,288,424 | residual, composition unknown |

Explicitly **not** closable with packet evidence (negative): measured stack/heap; tokenizer/activations/Engram/PI/head/data-buffer placeholders are all unbuilt; the "Lifetime and allocation ledger" table body is **missing from the packet**; complete decoder state and metadata sufficiency "unknown"; Python payload bounds exclude allocator overhead. KV accounting has three non-interchangeable definitions in play (348,160 context increment; 327,680 bare INT8 formula; 655,360 at 256 positions; legacy fp16 fixture 1,310,720) — none is a fit certificate. **Verdict: the ledger cannot be closed; minimum known gap is 20,976 B plus every unknown above.**

Latency side: per output token the streamed-head scenario moves **14,795,024 B** — a scenario, not a measured speed. PI-only at declared rates: 11.7→1.264532 s; 14.76→1.002373 s (zero margin); 19.46→0.760279 s; 18.545→0.797790 s. No candidate-wide rate follows; batching M positions does **not** yield M accepted autoregressive tokens (Astra's named accounting error). Contention is unmeasured: isolated service points only; ares does not model arbitration; N64brew was 403 — no priority folklore may be imported.

---

## 4. Teacher 248,320 → 16K next-token distribution

**Negative evidence first**: the figure **248,320 appears nowhere in the packet**, nor does "first-byte cylinder overlaps" — neither is defined, and I will not improvise derivations. What the packet does establish:
- A source-pinned **four-prompt screen and one partial full-prob row** exist; the **full-logit target path failed** on numerical-tolerance and host-wide Maya GPU2 overlapping-admission problems; the train-only shard is **unqualified** ("Invariants").
- **Disjointness/quality**: 178 legacy-train + 4 validation locked-evaluation hits unresolved; 297 train + 2 selection lexical candidates excluded without independent disposition; semantic/near-duplicate, source-family, and SFT all-turn scans incomplete; data remains UNCLEAN; leakage hold was lifted 2026-10-29 06:06Z with residual risk **owner-accepted, certification not performed**. Tokenizer discipline: re-tokenize from text with the Lightning-matched 16K tokenizer; do not reuse Q16 token-ID shards.
- **EOS/quantization**: not addressed anywhere in the packet (negative evidence). Full categorical 16K targets vs top-k/top-byte schemes (whatever "first-byte cylinder" means) is an open design question that must be defined before SCO-295/309 can produce qualified shards.

**ADVICE**: qualify the full-probability path on the four pinned prompts (tolerance pinned, admission exclusive) before any shard production; record the mapping definition (248,320→16K, EOS, quantization) as a spec artifact in SCO-301/295, not as an implementation side effect.

---

## 5. Sol/Astra: missed, contradicted, already done, what changes

- **Contradicted (by newer PHYS)**: Astra's integration-timing **NO-GO** rested on "Q6 A/S outputs wrong, hashes unstable at M≥2" (old ROM `6fe15c72…`, 2026-10-28 21:05Z, 128 vs 104 samples). The 09:04Z/09:06Z runs now show 256/256 samples zero-error with identical cross-boot hash maps. The NO-GO premise is superseded; Astra's *conditioning* ("conditional on a later correctness pass") is now partially satisfied — what remains unproven is whole-model exactness (hence R1).
- **Still standing**: Astra's "measure individual service times, a slow PI can hide SP slowdown" is unaddressed and is R4. Her five simulator corrections (PI routing readiness, DMEM liveness, SP output traffic, CPU ownership, fill/drain + useful-output accounting) map directly onto SCO-296, whose independent calibration currently FAILs at 32.4732% — R5.
- **Already done**: ring primitive (3 tests + 100 eight-row proposals vs oracle, incl. rollover) — but it is a replay, not journal-backed attention; synthetic linker fail-closed checks pass while deployment fit stays FAIL/unknown; two Q6 boot confirmations (commit `41c48abe`).
- **Missed by Sol/Astra**: neither addressed the **teacher-target qualification path** (R1's harness is N1, but the four-prompt full-prob qualification is unowned in both documents); neither produced the deployment manifest (R2), which both treat as someone else's E2/E3 work.
- **Negative evidence**: candidate tasks N2–N8, Astra's §2 matrix detail and §5 admission smoke, the ledger table body, E5 continuation, and the manifest-binding spec are all trimmed/absent from this packet — I could not evaluate them, and the SCO-334 salvage inventory is explicitly not complete.

**Bottom line**: the project is one manifest, one parity harness, and ~21 KB of ledger away from a buildable strict-fit candidate; it is zero-for-many on *measured* end-to-end token rate. Order R1→R5, keep the champion architecture, and let streaming and the two-buffer overlap — not architecture swaps or benchmark vanity — carry it to a single honest committed ≥1.0 tok/s point.
