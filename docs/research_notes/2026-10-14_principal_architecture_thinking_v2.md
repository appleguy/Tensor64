# Principal architecture thinking v2 — three-resource co-design (2026-10-14)

Labels as in the v1 decision note. All latencies here are ANALYTIC/HYP unless marked.

## 1. The N64 has three independent resources; current designs saturate one
- **RDRAM** (~4.2 MB of weight space after code/KV/buffers; 128-token KV is now ~0.1 MB at INT8 shared-KV).
- **PI** (13.99 MB/s planning rate, MEAS-PHYS benchmark).
- **RSP** (100–134 MMAC/s INT4, MEAS-PHYS fixtures, excl. scale epilogue).

Streamed G3/G11 saturate PI (756–888 ms/token) while the RSP idles ~40% of the time and RDRAM holds only a transient buffer. A pure resident core saturates RDRAM + RSP and leaves **PI completely idle**: wasting ~7–9 MB/token of free bandwidth at 1.5 tok/s. The best design should load all three.

## 2. Corollary: in a resident core, depth is nearly free in bytes
Once weights are resident, extra recurrent loops cost only RSP time. Resident d512/FFN1024 ×3 physical layers ≈ 6.7M MAC/pass. At ~120 MMAC/s and a 667 ms (1.5 tok/s) budget with ~40% for attention/scales/norm overhead, ≈ 48M matmul MAC/token → **up to ~6–7 loops** (18–21 effective layers) instead of 4. So the resident family should be sized: **max params that fit RDRAM, then max loops that fit the RSP budget.** Queue job L100 (loops 8, head128) tests depth 8 vs 4 at fixed resident bytes.

## 3. Proposed lead candidate: Resident Core + Streamed Knowledge (RCSK)
- **Resident reasoning core:** 1 group × 3 phys × 4–6 loops, d512, FFN1024, factorized head r128, INT4 (≈3.9 MB), shared-KV 128 tokens.
- **Streamed knowledge FFN(s):** 1–2 *unshared, single-pass* wide SwiGLU layers (e.g. d512→4096, ≈6.3M params, 3.1 MB INT4 each) inserted mid-stack, stored on cartridge SDRAM, **streamed every token while the RSP runs the resident loops before them**.
- Per token: PI ≈ 3.1–6.3 MB → 225–450 ms, fully overlappable with resident compute (~300–450 ms). Compute adds only 6–12M MAC. **Estimate 1.6–2.2 tok/s** (HYP), total params ≈ 17–23M, with facts stored in non-shared streamed weights where capacity matters most and recurrence stored in resident weights where reuse matters most.
- Why dense-streamed beats MoE here: a dense streamed layer is **perfectly prefetchable** (the address is known before the token starts). MoE must route first and fetch second, which serializes PI behind compute unless routing is predicted a token ahead. **Prefetchability matters more than sparsity on the N64.** If MoE is revisited, route from the *previous* token's hidden state (lookahead routing) so expert fetch overlaps compute; measure the quality cost of that lag.
- Falsifier: RCSK (L-job, needs a small `streamed_ffn_layers` arch option) vs L80 (same resident core, no streamed layer) vs L20 G3 at 1B tokens. RCSK must beat L80 on factual items of the 48×128 set; otherwise the PI bandwidth is better spent elsewhere (e.g. deeper loops only).

## 4. Data is probably the second-largest lever after token count
TinyStories-scale results show 10–30M models write coherent English when the data matches their capacity. Our corpus is general web/encyclopedic English. Propose a **teacher-distilled simple-English fact/explanation corpus** (local Qwen on the Mac Pro — now free after stopping the Gemma server; one large model per host) as a matched data arm: same model, 1B tokens, X% synthetic vs 0%. This is the cheapest test of "capacity-matched data" versus "more parameters".

## 5. Smaller points
- Factorized head r128 costs 1.1M MAC and 0.56 MB: always use it in N64 candidates unless L70/L80 show a quality loss.
- Dense INT3 packing only pays off with an RSP unpack (Sol sub-goal 2); until then, INT3 QAT runs measure only quality tolerance.
- Hold Engram until RCSK is measured; a hashed n-gram table is another prefetchable PI consumer and can compete for the same bandwidth later.

## Decisions
1. Lead hypothesis moves from "streamed G3" to **RCSK**; G3 remains the deployable fallback.
2. Next code task after the L10 verdict: `streamed_ffn_layers` arch option + RCSK queue job; teacher-distilled data arm.
3. Next physical task after PWD=5: Sol's resident-block ROM (measures the RSP budget that sets the loop count).

## Update 2026-10-14 (Sol sub-goal 2, `2026-10-14_sol_resident_block_rom_and_int3_pack_v1.md`)
- Build-only resident-block ROM ready (SHA `8f99aeff…`): 1 phys d512 layer ×4, INT4 8x64+FP16, 128-token INT8 KV, factorized head, CPU-reference bit-exact on host. Uses independent per-pass KV (conservative vs shared-KV). **Physical run awaits owner approval** — it is the measurement that fixes the resident loop budget.
- **Precision placement rule (ANALYTIC):** dense INT3 saves 24.8% bytes but the RSP unpack ceiling is ~40 MMAC/s vs 100–134 for INT4. So INT3 belongs only on **PI-bound streamed weights** (streamed FFN/experts, Engram rows), never on the **compute-bound resident core**, which stays INT4.

## Resident-block physical result (2026-10-14, `2026-10-14_resident_block_physical_v1.md`) — the bottleneck is CPU epilogue, not RSP/PI
- **MEAS-PHYS (bit-exact, strict-verified):** 1 d512 layer × 4 passes = 656.5 ms; factorized head 62.0 ms. Of the linear work (8.91M MAC): **CPU FP16 scale epilogue 389.5 ms (59% of block)**, RSP MACs only 68.9 ms (**129 MMAC/s**, consistent with fixtures), activation quant 18.6 ms. **CPU attention/softmax 155.2 ms** for ~0.5M MAC (≈3 MMAC/s). Head vocab step 57.6 ms (also epilogue-bound).
- As built: 3 resident layers × 4 passes ≈ 2.0 s/token (0.49 tok/s) — ANALYTIC from measured stage times.
- **Diagnosis:** the 8×64 tile format is ideal for the RSP — one 8-lane vector holds the 8 row partial sums of a tile, so per-tile scaling is **one VMULF/VMACF per tile** if scales are exported as fixed-point (Q-format) instead of FP16 and applied on the RSP. Attention over a 128-token INT8 KV is ~131K MAC/pass and belongs on the RSP in fixed point.
- **Projected after moving epilogue + attention to RSP (ANALYTIC, from measured RSP rate):** ≈30–35 ms per layer-pass (linear 17 + quant 5 + scale ~2 + attention ~2 + misc ~5) → 3 layers: 4 passes ≈0.40 s (~2.5 tok/s), 6 passes ≈0.60 s (~1.7), 8 passes ≈0.80 s (~1.25), head ≈10–15 ms.
- **Implications:** (1) Every earlier streamed-G3 latency estimate also hid this CPU epilogue; all designs are currently CPU-bound. (2) Top engineering priority = RSP-side scale epilogue + RSP attention (ucode). (3) Export format change: fixed-point per-tile scales (keep FP16 for host parity tests). (4) Pass-count decision waits for the fixed kernel's measurement, but 6 passes at ~1.7 tok/s looks feasible.

## Engram v2 verdict (2026-10-14, MEAS-TRAIN, SHAs verified; extract T:\z-scratch\t64q1\evals\L80_L110_extract_20261014.md)
| Job | val NLL gen / reas | rep-3gram | on-topic 48×128 (pretrain-only) |
|---|---|---|---|
| L30 resident, tied full head | 3.417 / 3.109 | 0.41 | — |
| L80 resident, head r128 | 3.518 / 3.184 | 0.45 | 13/48 (0 correct) |
| L110 = L80 + Engram v2 | **3.305 / 3.031** | 0.30 | 22/48 (0 correct) |
- **Engram v2 works:** −0.21 NLL at matched active compute; gap grows monotonically with tokens (−0.16 → −0.21); gate never collapses and ends U-shaped (selective). Costs ~528 B/token of prefetchable fetch and ~69 MB off-RDRAM storage — exactly the N64 trade we want. The old Engram failure was implementation (no zero-init, single head, junk-blind gate), not the idea.
- Table telemetry saturated (all rows touched; bigram space ≫ rows) → capacity-limited → **L160 (rows ×4)** queued first; SD/cart tier makes large tables cheap.
- **Factorized head r128 costs +0.10 NLL** (L80 vs L30). With a resident core PI is otherwise idle, so stream the full tied head (2.1 MB ≈142 ms @14.76 MB/s, overlappable) instead of factorizing → **L150 (L30 + Engram)** queued.
- Depth extrapolation (L80 at 6/8 loops) is worse than trained depth 4; depth must be trained (L100, L140).
- QAT start causes a ~0.07–0.09 NLL bump that only partly recovers by run end; revisit QAT schedule (earlier/gradual) later.
- **Lead architecture now: resident INT4 core + streamed full head + Engram v2 (+ later streamed FFN/experts).**

## MILESTONE 2026-10-14: first trained model end-to-end on a physical N64 (MEASURED-PHYS, strict-verified)
- L30 resident core (3 phys × 4 loops, d512, FFN1024, INT4 8x64 + Q0.15 RSP tile scales, tied full 8192×512 head, 128-token KV), ROM `facb092f…`, SRAM `de76dbb7…`, evidence `Tensor64-Private/working/t64q1/e2e_L30_v1/hw_run2/`, note `2026-10-14_e2e_decoder_L30_v1.md`.
- **5 prompts × 32 greedy tokens bit-exact vs host simulator (tokens + logit CRCs). 547.7 ms/token = 1.83 tok/s. RDRAM high-water 6.36 MB (2.03 MB free).**
- Per-token ms: RSP INT4 GEMV 297, head 49, activation quant 46, act 42, epilogue 36, attention ≈47 (key 21.5 + val 15 + softmax 10.4), norm 11, rope 4.6, argmax 1.9.
- Host parity vs PyTorch QAT: teacher-forced top-1 158/160; free-running 121/160 — divergence is from INT8 per-token KV quant (without it 160/160).
- Text is fluent, non-factual (as GPU evals predicted): e.g. "The moon is a planet that is not a planet…".
- **Implications:** the resident-core family meets the speed target with ~0.45 s/token headroom to the 1.0 tok/s floor; that headroom can buy Engram fetch (prefetchable), more passes, or a streamed knowledge layer. Next speed levers: GEMV (54%), activation quant + act (16%), head (9%). Quality is now the binding problem → knowledge data + longer training (L200) + SFT.

## Context-length caveat (2026-10-15, Sol follow-up `ecd1c79`)
- All decoder physical timings so far (e2e L30 547.7 → kernel-lib opt5 451.7 ms/token; simulator held-out 971.5 ms) used short prompts averaging **23.7 active KV positions**. RSP K/V dots already process all 128 padded slots, but CPU softmax scales with context: ~11.6 ms/token now, ~50 ms/token extrapolated at 128 positions (HYP, outside calibration domain). Realistic full-context rate ≈ 490 ms/token (~2.0 tok/s) until a full-context physical run exists — **required next measurement (SOL5 item 1).**
- Frozen loop-0 KV saves ≈5.5% per layer-pass (48.7→46.0 ms, ANALYTIC) and is already in the e2e numbers. DMEM double-buffering already exists. Largest remaining lever: GEMV+head inclusive throughput 97→105–120 MMAC/s (≈23–58 ms/token, target scenario).
