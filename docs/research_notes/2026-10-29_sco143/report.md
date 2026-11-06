# SCO-143 — Text and block diffusion for Tensor64

**Revised recommendation after owner feedback at 09:07Z: retain a bounded sparse-only screen as a proposal for a separately scoped execution assignment. No screen or diffusion implementation has been accepted.** Prioritize block-causal masked diffusion with blocks 8 and 16, retaining block 4 as a control. Compare against the same sparse, tiered-storage student using ordinary next-token generation and cheap drafting/MTP. Dense-only students are disqualified in every arm; dense literature models remain external evidence only.

**Evidence status:** REPORTED = a source author's result, not reproduced here; ANALYTIC = derivation or arithmetic; HYPOTHESIS = proposed experiment or unverified transfer. All new numerical work here is **ANALYTIC / UNCLEAN**. No Tensor64 quality, acceptance, throughput, GPU, EMU or PHYS result is claimed. Literature coverage is non-exhaustive, searched on **2026-10-29 before 18:00Z**. Source versions are pinned below where inspected.

## Owner explanation and dense-only exclusion — revised 09:07Z

**What this does:** test whether Tensor64 can produce a short group of tokens while sharing the expensive work of fetching model weights from cartridge. Ordinary next-token generation writes one token and then repeats. Block diffusion starts with, for example, eight blanks, predicts the missing tokens together, and fills or revisits the block over several passes before continuing. The block-generation mechanism is described in [BD3-LM, arXiv:2503.09573v2](https://arxiv.org/html/2503.09573v2). Applying it to Tensor64's sparse architecture is our untested proposal, not that paper's demonstrated result.

**Why investigate it:** cartridge transfers can dominate latency. In an idealized eight-token block completed in four passes, the transfer cost per output token would be half the ordinary one-token-per-pass cost, if each pass fetched the same bytes. This is an ANALYTIC illustration, not a speed prediction: extra expert fetches, cache-building, repeated arithmetic, and reduced text quality can erase the saving. There is no measured Tensor64 win.

**What would be trained:** a small version of the sparse Tensor64 design, retaining routed expert banks, hashed Engram tables, the looped shared core and the compact output head. One branch learns ordinary next-token generation; matched branches learn to fill masked blocks. A multi-token-prediction (MTP) branch learns to propose several next tokens for verification. Autoregressive (AR) describes generation order, not a dense architecture: these AR/MTP controls must use the same sparse student. No dense-only baseline, dense-only warm-start model, or dense-only diffusion student is to be trained. Any existing teacher is frozen and separately identified; this proposal includes no teacher training.

**How it uses the machine:** cartridge holds expert banks and Engram tables; bounded working weights, fetched rows, activations and attention state occupy RDRAM; RSP DMEM holds the current compute tiles and DMA buffers. The resident shared core/head allocation must be explicitly budgeted rather than assumed to fit. CPU/RSP work, cartridge transfers and RDRAM traffic must all be accounted for. These placements are HYPOTHESIS until an export and peak-live ledger demonstrate them. Training may hold sparse banks in GPU memory; deployment accounting must still model real cartridge-to-RDRAM-to-DMEM movement and conditional routes. GPU residency is not evidence of N64 fit.

**What success would mean:** equally useful completions with fewer actual cartridge bytes and lower total latency than the best sparse AR/MTP control, while fitting 8 MiB. Using all tiers alone is insufficient: a design can still saturate a bus or spend too long recomputing. The screen must count expert unions, Engram fetches, loop reloads, DMA and attention/head work. A dense-only shortcut invalidates the screen rather than serving as a fallback.

**What happens next:** revise and review this research design. A later execution assignment could run the bounded sparse screen after fresh current resource admission. This assignment launches no download, inference, training, scoring, paid service or host change. The owner's rejected confirmation remains rejected; this revision is not acceptance of the earlier proposal.

## 1. What the literature establishes

Reported throughput on H100/A100 is evidence that the algorithm can amortize weights on those machines. It is not an N64 speed estimate. Likelihood bounds, exact AR likelihood, external-model generative perplexity, task pass@1, and benchmark averages measure different things. Do not rank them in one quality column.

| Family / exact primary lineage | REPORTED properties and evidence | Implication for this lane |
|---|---|---|
| SEDD, [arXiv:2310.16834v3](https://arxiv.org/html/2310.16834v3) | Learns discrete probability ratios using score entropy; absorbing-mask and uniform replacement variants. Small/medium results sometimes beat GPT-2 on zero-shot likelihood bounds, but not on every dataset; those GPT-2 comparisons are not a controlled training-data match. | Establishes discrete diffusion feasibility, not near-AR few-step coding at 90M. |
| MDLM, [arXiv:2406.07524v2](https://arxiv.org/html/2406.07524v2), Tables 1–2 | Masked denoising with a simplified weighted cross-entropy objective. At 110M on LM1B: 33B-token MDLM PPL upper bound 27.04 versus retrained AR 22.32; at 327B, 23.00 versus 20.86. OWT table: MDLM bound 23.21 versus AR 17.54. | More training narrows some gaps; it does not establish 4–8-step parity. Padding, packing and token accounting matter. |
| BD3-LM, [arXiv:2503.09573v2](https://arxiv.org/html/2503.09573v2), Tables 3, 7; Appendix C | AR over blocks, bidirectional masked diffusion inside each block, reusable completed-prefix KV. The inspected version describes 110M models. LM1B packed-data table: AR 22.83; BD3 bounds 28.23/29.83/30.60 at blocks 4/8/16. Its sample comparison uses a nominal 5,000-step schedule with unchanged-state caching, about one network evaluation per generated token, not a demonstrated 4–8-pass regime. | Strongest directly relevant small-model architecture, but block-size quality loss is visible. A nominal scheduler step is not a weight pass. |
| DiffuGPT / DiffuLLaMA, [arXiv:2410.17891v3](https://arxiv.org/html/2410.17891v3) | Adapts GPT-2 at 127M/355M and LLaMA at 7B. At 127M, LAMBADA accuracy 21.6 versus GPT-2 25.9; at 355M, 30.3 versus 37.7. Some other tasks improve. Appendix generation evaluations often use steps equal to output length; the 7B latency example uses 256 steps for 1,024-token output. | Small-scale AR-to-diffusion conversion is real. It is not proof of broad small-model parity or near-one-pass decoding. |
| LLaDA, [arXiv:2502.09992](https://arxiv.org/abs/2502.09992); Dream, [arXiv:2508.15487](https://arxiv.org/abs/2508.15487) | LLaDA trains masked diffusion from scratch and reports an 8B model competitive on selected LLaMA3-8B tasks. Dream 7B uses AR initialization and noise rescheduling, with controllable speed/quality and infilling. | These 7–8B results cannot fill the 100M–1B evidence gap. Their adjustable denoising budgets must accompany every quality claim. |
| Fast-dLLM v2, [arXiv:2509.26328v1](https://arxiv.org/html/2509.26328v1) | Qwen2.5-1.5B/7B adaptation; prefix block cache plus sub-block caching and confidence decoding. At 1.5B, reported benchmark average 45.0 versus matched-data AR fine-tune 44.3. Appendix token accounting is 3.15B for 1.5B and 1.31B for 7B, more specific than the abstract's approximately 1B. Default block/sub-block 32/8. A threshold experiment reports 39.1→101.7 tokens/s on GSM8K with a quality tradeoff. | Useful adjacent-scale positive evidence, above the requested 1B ceiling; caches and thresholds are algorithm-specific. |
| OPDLM, [arXiv:2606.06712v1](https://arxiv.org/html/2606.06712v1), Appendix A.1 | AR-to-block-diffusion on-policy logit KD. At 0.6B, 48M training tokens: MATH500 28.0 versus Simple-dLLM 15.8, but HumanEval 20.1 versus 45.7 and MBPP 24.9 versus 54.0. Corpora/training budgets differ. Larger-teacher 0.6B ablation improves some scores, not all. | Direct 2026 sub-1B KD evidence exists, but it is mixed and not LFM2.5→Tensor64. |
| SDTT, [arXiv:2410.21035v2](https://arxiv.org/html/2410.21035v2); Duo, [arXiv:2506.10892v1](https://arxiv.org/html/2506.10892v1); Duo II, [arXiv:2602.21185](https://arxiv.org/abs/2602.21185) | SDTT compresses diffusion sampling trajectories at roughly 169M/424M/863M, preserving selected downstream measures. Its headline 8× latency timing used **untrained** approximately 1.3B architectures, batch 8, A100—not a trained-model quality/speed pair. Duo's 170M uniform-state diffusion permits token revision and consistency distillation; eight-step OWT examples report generative PPL 121.02 before versus 79.24 after distillation. Duo II improves quality/entropy tradeoffs with predictor-corrector sampling. | Few-step distillation deserves a control, but uniform-state correction costs extra evaluations. Generative PPL plus entropy is not coding competence. |
| Mercury Coder, [arXiv:2506.17298](https://arxiv.org/abs/2506.17298) | Reported Mini/Small H100 throughput 1,109/737 tokens/s, with commercial-scale coding evaluations and a proprietary inference engine. | “Mini” does not establish a sub-1B parameter count. This report does not expose enough architecture/sampler detail to cost an N64 student. |
| Gemini Diffusion, [official model page](https://deepmind.google/models/gemini-diffusion/) | Page reports 1,479 tokens/s **excluding overhead**, 0.84 seconds overhead, averaged across reported evaluations. HumanEval 89.6 versus Flash-Lite 90.2; GPQA Diamond 40.4 versus 56.5. | Vendor-reported speed/quality operating point; no disclosed small architecture, exact pass count or arXiv artifact on this page. |
| DiffusionGemma, [arXiv:2608.00146v1](https://arxiv.org/html/2608.00146v1) | Converts Gemma 4 26B A4B; table counts 25.2B total/3.85B active. Uses 256-token canvases, about 12 denoising steps on average, approximately 20 tokens/forward and 1,500 tokens/s H100. Reports a quality penalty versus its AR starting point. PG-19 canvas routes to about 84 unique experts versus 8 for an AR token. | Particularly relevant warning: parallel MoE increases the union of fetched experts. Its 256-token canvas is not the proposed N64 block of 4–16. |
| Multi-Block DLM, [arXiv:2606.29215v2](https://arxiv.org/abs/2606.29215v2) | Concurrent block training plus a bounded block buffer; reports average tokens/forward 3.47→6.19 and accuracy 79.95→81.03 on its math/code suite. | Late-2026 progress is material, but multi-block state and expert union require fresh costing. These numbers do not predict 16K/256 acceptance. |

**Late-2026 lineage update (REPORTED):** [LLaDA2.1, arXiv:2602.08676](https://arxiv.org/abs/2602.08676) adds token-to-token editing alongside mask-to-token decoding, with distinct speed/quality thresholds, releasing 16B Mini and 100B Flash models. These are not 100M–1B total-parameter students. [Inception's Mercury 3 announcement](https://www.inceptionlabs.ai/blog/introducing-mercury-3), dated October 19, 2026 in its [official blog index](https://www.inceptionlabs.ai/blog), reports 1,068 tokens/s on NVIDIA GPUs and more than 40× Mercury 1's total parameter count. It does not identify a sub-1B model or provide the per-pass byte/step evidence needed here. Treat these as newer family members, not as the 2025 Mercury Coder artifacts above.

Parameter counts above retain each paper's stated convention; embedding and active-versus-total accounting have not been normalized across sources.

**Caching distinction (ANALYTIC):** unchanged-state denoiser-output caching skips evaluations when the noisy input has not changed. It is not ordinary causal KV caching. Exact completed-prefix caching requires a block-causal architecture in which the prefix cannot attend to later noisy blocks. Current-block KV generally changes after denoising; freezing selected token representations can be an approximation or require special training. Count any clean-block cache-build pass explicitly. Check the executable attention mask and cache update, not just the method name.

**Distillation direction:** AR→diffusion adaptation/KD, diffusion→fewer-step diffusion, and diffusion-assisted AR drafting are separate lanes. None of the sources above establishes a matched 90M text-diffusion→AR-student coding win. Training an AR student on diffusion-generated text is possible sequence KD (HYPOTHESIS here), but leaves the deployed decoder AR. “Autoregressive Distillation of Diffusion Transformers,” [arXiv:2504.11295](https://arxiv.org/abs/2504.11295), evaluates image generation; it is not text evidence for that claim.

## 2. What counts as acceptance or tokens per pass

**ANALYTIC:** vocabulary 16,384 and context 256 do not determine acceptance. Token entropy, dependencies, teacher/student mismatch, quantization, confidence calibration, EOS, routing and the sampler do. There is no defensible point prediction for Tensor64 from the supplied facts.

Define a forward as **one complete logical-depth model evaluation** on the positions being processed. It includes both traversals of the five shared groups. This is not one unique physical-weight read: cartridge reloads, expert unions and cache-resident weights change actual bytes.

For diffusion, let B=M positions, K denoising forwards, J clean-cache forwards, and phi = useful emitted tokens divided by B (including partial final blocks/EOS/retries in aggregate). With equal work per forward:

- Useful commits per forward: g = phi B / (K+J).
- No AR verifier accepts these tokens: the sampler commits them, potentially with reduced quality. Confidence is not exact distributional acceptance.
- For variable blocks or steps, use total useful emitted tokens / total forwards, not the average of per-block ratios.
- A remasking sampler may revise tokens and increase K; do not count intermediate predictions as emitted tokens.
- Output-head work can skip settled positions, but their contextual core representations may still need recomputation.

For exact speculative AR, use gamma=M−1 proposals and a verifier that also provides a correction/bonus token. If conditional proposal acceptance were a constant p, then E[commits] = sum(i=0..gamma) p^i. This IID simplification is a sensitivity exercise; real measurements must record prefix-survival curves.

| M verifier positions | p=0.5 | p=0.8 | p=0.9 |
|---|---:|---:|---:|
| 4 | 1.875 | 2.952 | 3.439 |
| 8 | 1.992 | 4.161 | 5.695 |
| 16 | 2.000 | 4.859 | 8.147 |

Exact speculative sampling preserves the target distribution with the proper accept/reject and residual sampler: [Leviathan et al., arXiv:2211.17192v2](https://arxiv.org/abs/2211.17192v2). Greedy prefix verification preserves greedy output; typical-acceptance heuristics need separate quality accounting.

| Candidate | What can save PI traffic | What can erase the gain |
|---|---|---|
| Plain streamed AR | One committed token per target evaluation; baseline | Loop reloads, output head, Engram random row fetches |
| AR + small resident drafter | Several verified tokens from one target weight traversal | Draft latency/state, target expert union, M/E compute amplification |
| Medusa / MTP heads | Reuses trunk state; parallel proposals verified in one target traversal | Extra head bytes/MACs, branch-tree nodes, declining acceptance; independent heads alone are not a joint exact sampler |
| EAGLE-style drafting | Cheap feature-level proposals and target verification | Drafter/head residency and sequential drafting; train and verify costs |
| Block diffusion | B/(K+J) commits per traversal before phi and byte inflation | K repeats of core compute, cache finalization, expert union, quality at small K |
| Diffusion drafter + AR verifier | One-pass parallel draft plus exact AR verification | Both components must fit; no inference of a standalone diffusion student's quality |

Primary comparison lineages: [Medusa, arXiv:2401.10774](https://arxiv.org/abs/2401.10774), [EAGLE, arXiv:2401.15077](https://arxiv.org/abs/2401.15077), [MTP, arXiv:2404.19737](https://arxiv.org/abs/2404.19737). MTP's reported gains strengthen with scale, so its large-model speedup is not assumed at 90M. A relevant 2026 bridge is [DFlash, arXiv:2602.06036](https://arxiv.org/abs/2602.06036): one-forward block-diffusion drafting conditioned on target features, with reported >6× GPU acceleration. That is speculative AR, not a teacher-free diffusion decoder.

**Bandwidth break-even:** let S1 be AR target bytes per forward, r=S(M)/S1 the parallel target-byte inflation, and Sd total drafter/head bytes per verification round. Speculative byte speedup is E/(r+Sd/S1). Diffusion byte speedup is phi B/[(K+J)r]. A method raises end-to-end tokens/s only if its amortization also beats compute, attention, routing, transfer setup and sampling costs.

**MoE risk (ANALYTIC):** if E experts are equally likely and each position independently selects k distinct experts, expected union is E[1−(1−k/E)^M]. With E=8,k=1,M=8 this is 5.25 experts, versus one for an AR token. If 80% of AR streamed bytes were expert weights, r≈0.2+0.8×5.25=4.40. B=8,K=4,J=0 would then have only 2/4.40≈0.45× the AR bandwidth ceiling. This is a hypothetical routing distribution, not a prediction. Correlated routing or block-consistent expert selection might improve reuse, at a quality cost to test.

## 3. N64 cost model

Inputs supplied by the assignment: stock 93.75 MHz VR4300, 4 KiB RSP DMEM, 8 MiB RDRAM, cartridge capacity up to 512 MB; 5 MB/s PI is **one supplied rung**, not universally measured bandwidth. d≈512, five shared groups traversed twice, 16K vocabulary, rank-128 head, conditional streamed weights, approximately 90M stored parameters and total attention window 256.

For useful block output U=phi B, general accounting is:

- PI bytes/token = [sum over denoise/cache forwards of S_s(B) + retry/extra fetch bytes] / U.
- MAC/token = [sum over forwards of F_s(B)] / U.
- Streaming time/token = bytes/token / measured PI bandwidth.
- Optimistic perfectly overlapped time is at least max(stream time, compute time, other independent bottlenecks). A serialized upper estimate adds the components; real overlap must be calibrated because PI/RSP/CPU can contend for RDRAM.
- No universal effective MAC/s follows from CPU frequency. Use kernel and end-to-end calibration.

The next table sets **phi=1, r=1, S(B)=5.00 decimal MB per full forward** purely to expose arithmetic. This is not an inferred weight size or a feasible allocation for the draft. Billed bytes include whatever the future trace establishes. J=1 columns show a separate full clean-cache pass; implementations that avoid it must demonstrate valid caches.

| B | K | g, J=0 / J=1 | MB/token, J=0 / J=1 | PI-only t/s ceiling, J=0 / J=1 | Full-core MAC multiplier/token, J=0 / J=1 |
|---|---|---|---|---|---|
| AR=1 | 1 | 1 / — | 5 / — | 1 / — | 1 / — |
| 4 | 4 | 1 / 0.80 | 5 / 6.25 | 1 / 0.80 | 4 / 5 |
| 4 | 8 | 0.50 / 0.444 | 10 / 11.25 | 0.50 / 0.444 | 8 / 9 |
| 8 | 4 | 2 / 1.60 | 2.50 / 3.125 | 2 / 1.60 | 4 / 5 |
| 8 | 8 | 1 / 0.889 | 5 / 5.625 | 1 / 0.889 | 8 / 9 |
| 16 | 4 | 4 / 3.20 | 1.25 / 1.5625 | 4 / 3.20 | 4 / 5 |
| 16 | 8 | 2 / 1.778 | 2.50 / 2.8125 | 2 / 1.778 | 8 / 9 |

Multiply MB/token by r/phi; divide ceilings by that factor. With a different S, scale bytes linearly. Even the optimistic B=16,K=4 regime needs S≤20 MB/forward to meet 1 t/s on PI alone (≤16 MB if J=1); r/phi and all other time reduce that allowance. First-token latency is a whole-block issue: at illustrative S=5 MB, K=4 implies at least four seconds before final block emission without early safe commits.

K counts actual non-skipped full forwards. For a time-independent absorbing sampler that only unmasks and caches unchanged states, more than B state-changing denoising evaluations is redundant. The B4/K8 row is a requested cost sensitivity for implementations that still execute those passes or allow revision; it is not a claim that basic cached MDLM needs eight evaluations for four tokens.

**MAC detail (ANALYTIC, full-MHA reference, not an exact draft count):** for L=10 logical depths, d=512, and prefix+block=256, QK+AV is 2Ld×256 = 2.621440M MACs per position per forward. Four d×d attention projections add 10.485760M. The factorized head adds d×128 + 128×16384 = 2.162688M. Combined structural subtotal is **15.269888M**, before routed FFNs, routers, Engram mixing, norms and sampling. GQA changes projection counts; real architecture can replace these assumptions.

Thus AR's reference subtotal is 15.27M MAC/token; K=4 diffusion is 61.08M (76.35M with J=1); K=8 is 122.16M (137.43M with J=1). Add (K+J) times the per-position FFN/router MACs, then divide by phi. B changes streaming amortization, not the K-fold arithmetic when every block position is recomputed. Mask-only output evaluation can lower the head term. Full-context recomputation instead of stable prefix KV makes costs much worse.

**Storage is not active traffic:** 90M parameters are 45.0 MB raw INT4 or 67.5 MB raw six-bit, before scales, packing, alignment and metadata. Streaming all of that each forward gives AR PI ceilings 0.111/0.074 t/s; even ideal B16/K4 yields only 0.444/0.296 t/s. Two loop traversals can add reloads if the shared groups cannot stay resident. Consequently conditional active weights, caching and actual byte traces are essential; total parameter count alone cannot support the target.

**RSP diagnostic supplied in the task:** INT4 tile Count ticks for M=1/2/4/8 are 1,158/1,821/3,147/5,799. Relative tile times are 1/1.573/2.718/5.008. At B8,K4,J0 the tile time per committed token is 4×5.008/8≈2.504 times AR, even while ideal PI bytes/token halve. This is precisely the compute/bandwidth tradeoff. It excludes full kernels, DMA, routing, attention, head, synchronization and sampling; no t/s conversion or M16 measurement is claimed.

## 4. RDRAM and bidirectional-block attention

**ANALYTIC:** attention uses an immutable clean prefix plus a mutable block, with total window 256. Looping shared weights does not make depth-specific KV identical.

| Allocation assumption | B=4 | B=8 | B=16 |
|---|---:|---:|---:|
| Current-block KV, 10 depths, d512, INT8 | 40 KiB | 80 KiB | 160 KiB |
| One-layer score matrix, 8 heads, B×256, 16-bit | 16 KiB | 32 KiB | 64 KiB |
| Within-block scores alone, 8 heads, B², 16-bit | 256 B | 1 KiB | 4 KiB |
| Full B×16K logits, 16-bit | 128 KiB | 256 KiB | 512 KiB |
| One-layer Q/K/V, d512, 16-bit | 12 KiB | 24 KiB | 48 KiB |

Total prefix+block KV at 256 tokens and 10 depths is **2.50 MiB INT8**, or **5.00 MiB at 16-bit**, before scales. The current-block row is a component of that total, not an extra allocation when total context remains 256. Additional scratch for updating cached blocks may require a second buffer. GQA reduces KV in proportion to KV width.

At B16 even the within-block score matrix alone fills DMEM; it cannot coexist there with vectors, weights, accumulators and DMA buffers. Stream/row-tile scores with online softmax and RDRAM backing. Full attention to the prefix remains necessary. All logits need not be resident: stream vocabulary chunks and maintain argmax/top-k or numerically stable sampling state, but charge softmax and confidence selection.

Rank-head weights are 2,162,688 coefficients, approximately 1.03125 MiB raw INT4; multiple unshared MTP vocabulary heads can multiply this cost. Engram rows, scales, expert double buffers, code/stack/framebuffer, activations, DMA descriptors and tokenizer storage all compete with KV. A byte-accurate **peak live** allocation ledger is still required. These subtotals do not establish strict-RDRAM fit.

**Engram / recurrent-core compatibility (HYPOTHESIS):** stable-prefix n-grams may be cached; within-block hashes must use the actual noisy/committed state, never clean training targets. Mask placeholders must be explicit and unseen combinations tested. Changing tokens can change both Engram row fetches and expert routes each step. Test INT4/Q6 and INT8/INT4 row QAT with noisy masks; float confidence thresholds may fail after quantization. These interactions make a separate Tensor64 screen necessary.

## 5. Distilling from an AR LFM2.5 teacher

**Yes in principle; exact small-architecture transfer is unproven.** Sequence-level KD is tokenizer-agnostic: generate teacher text, decode to bytes/text with a fixed normalization, retokenize with the frozen 16K student tokenizer, then train masked denoising on that text. This transfers a sequence distribution approximately; it does not require or justify copying teacher logits across vocabularies.

“LFM2.5” does not identify a checkpoint. [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) is a public candidate lineage, not a claim about the local teacher. Before any screen, resolve the already selected teacher and record repository, immutable revision, weight hashes, precision, tokenizer hash, chat template, generation settings and license. Also pin the student tokenizer and training/split manifests. The model card's causal generation interface supports sequence KD; no local teacher was loaded.

**Proposed objective (HYPOTHESIS):**

1. Keep the completed prefix clean; sample a masking rate t for the target block and mask each eligible token with probability t. Use a dedicated MASK symbol without silently changing the deployed 16K output vocabulary (e.g. separate input-only mask embedding).
2. Base denoising loss: expected sum over masked positions of −log p_student(clean token | clean prefix, noisy block), weighted 1/t for a linear masking schedule. Use a low-discrepancy sampler; measure variance. If clipping/sampling schedules change, retain correct importance weights or explicitly label a biased surrogate. Do not silently discard nearly-all-masked states required at inference.
3. Start with hard sequence KD plus original permitted text, identical data mix for the AR/MTP controls. After that, optionally train on student rollout states. Same-tokenizer causal teacher logits can supply forward KL at masked positions using a clearly specified completed rollout prefix. OPDLM provides empirical precedent; teacher and denoiser still have different conditionals, so this is an auxiliary distillation target, not an identity.
4. For different tokenizers, **do not compute KL on unmatched token IDs**, sum similarly spelled token logits, or align position i to position i. Teacher tokens can cross student boundaries. Use hard retokenized sequence targets first. Soft cross-tokenizer KD needs a documented byte-boundary alignment/marginalization method and normalized mass/tail handling; it is outside the first screen.
5. The AR teacher cannot supply a true right-context-aware masked conditional in a single ordinary causal pass. Sampling complete teacher sequences and corrupting them gives legitimate denoising examples. It does not provide exact teacher posteriors for arbitrary holes. Keep teacher targets and student inputs separately auditable.

2026 evidence also cautions against treating transfer as automatic: [ForkLeft, arXiv:2609.32448v1](https://arxiv.org/abs/2609.32448v1) explicitly addresses causal-prefix versus bidirectional-context mismatch at 4B/8B. [DreamingGoose, arXiv:2609.34253v1](https://arxiv.org/abs/2609.34253v1) reports partial language-model transfer and failed retrieval before a curriculum when changing both architecture and denoising objective. Neither demonstrates this 90M student, and the latter cautions against changing recurrence and diffusion simultaneously.

## 6. Bounded small-scale screen — proposed, not run

**HYPOTHESIS / UNCLEAN.** This is a falsification screen, not a scale-law or final-capability run. The budget below remains a proposal; this research report does not authorize execution. Before a GPU job, obtain the fresh current WRX admission snapshot with timestamp and hash via SCO-136/SCO-124. No paid service, host modification or console action. Initiate nothing at or after **2026-10-29 18:00Z**; if admission/time is unavailable, retain this design for a newly scoped execution window.

**Student:** approximately 25.5M unique parameters: 16K vocabulary, d256, five attention/FFN groups looped twice, eight top-1 experts/group with gated FFN width512, rank128 head, approximately 2M Engram coefficients. Use eight query heads with explicit KV width and the same causal/block-causal depth convention. Approximate parameter count includes 4.19M input embeddings, 15.73M experts, 1.31M attention weights, 2.13M head and 2.10M Engram plus small routers/norms. Exact exporter count must precede training. This is a sparse MoE/Engram research student in every arm, including the AR starting checkpoint and MTP branch. Only routed experts and addressed Engram rows participate for a position; dense attention/head operations inside that sparse model do not make it a dense-only student. No dense-only surrogate or separately trained dense warm-start is allowed. GPU residency during training does not change the required tiered deployment design. At 25.5M coefficients, even raw INT4 storage is about 12.75 MB before metadata, exceeding 8 MiB; this is not a complete N64 memory proof.

**Architecture audit before training (required scope check):** resolve the exact architecture/export revision and count total versus per-position active parameters; verify eight top-1 expert banks per group, hashed Engram addressing and the looped core in every trainable arm. Reject any dense-only replacement, including a dense AR initialization. Specify what resides on cartridge, in RDRAM and in RSP DMEM; include a peak-live allocation and a trace accounting for conditional expert unions, table rows, shared-core/head reloads, cache builds and both loop traversals. Check both all-masked and partially filled blocks. A host trace or analytic ledger remains HOST/ANALYTIC and must not be called measured N64 throughput. Missing or failing evidence keeps execution/implementation selection deferred; do not simplify to a dense model to meet the GPU-hour budget.

**Matched arms and budget:**

| Work | Maximum model-presented student tokens | Aggregate GPU-hour ceiling |
|---|---:|---:|
| Frozen-teacher sequence production/scoring, tokenizer checks | ≤5M teacher output tokens; shared across arms | 2 |
| Shared sparse MoE/Engram AR starting checkpoint on permitted training role | 100M | 4 |
| Same sparse AR student + 2/4-position MTP branch | 25M | 1.5 |
| Sparse block-diffusion branches B4, B8, B16 from the same sparse AR checkpoint | 25M each | 4.5 total |
| Evaluation, quantized trace collection | No evaluation training | 2 |
| Repeat winner and MTP control with second branch seeds | 10M each | 2 total |
| **Hard total** | **≤220M student-presented tokens, ≤5M teacher outputs** | **16 GPU-hours** |

GPU-hours include rollout, teacher and evaluation time; no estimate of WRX speed is implied. Use a global batch of 8,192 student tokens (32 packed length-256 sequences), with gradient accumulation set by available memory. The first calibrated 1,000 optimizer steps consume 8.192M tokens within the AR budget and set attainable token counts within ceilings; calibration is not an extra run. If any stage hits its ceiling, stop that stage and mark the comparison incomplete; do not silently increase resources. Branch budgets include a final 2M-token QAT segment. Use the same precision/data order rules and log both unique corpus tokens and presented tokens. Second branch seeds share the base checkpoint and are not independent pretraining replications.

A ≤512 KiB resident n-gram drafter, built only from the same allowed training role, provides a cheap AR speculative baseline without another large checkpoint. Include its tables, lookup cost and state in the memory/byte accounting. MTP heads may share a vocabulary projection only if the architecture and export explicitly implement it.

**Decode sweep:** B={4,8,16}, K={1,2,4,8}; K1/2 tests the earlier revival trigger rather than assuming it. Fixed schedules first; then confidence cutoffs {0.8,0.9,0.95} on development only, with explicit forced-finalization/EOS rules. Count all cache, retry and no-change forwards. Evaluate AR plain, AR+resident draft and MTP with the same sampler semantics; require exact/greedy verification for quality-preserving baseline claims. Capture measured routing traces and emitted lengths, plus bytes with and without feasible resident caches. Cache correctness is tested against uncached execution.

**Metrics and holdout:** use a manifest-defined development/evaluation role that is distinct from the never-read lockbox role; no lockbox training or scoring. At least 2,000 held-out prompts spanning prose, executable small code, structured output, exact copying/retrieval and short deterministic tasks, with paired seeds and prompt strata of roughly 32/128/240 tokens (reserve block space inside the 256 window). Record output length, EOS padding waste, syntax/compile success, exact answer and code-test success, repetition, diversity and external teacher scoring separately. Use group-aware dedup/splits and paired confidence intervals. Small-model benchmark scores near zero make relative percentages unstable.

Measure masked NELBO with Monte Carlo uncertainty and AR NLL on identical student tokens as a conservative likelihood check; neither a weak bound nor teacher preference alone decides the lane. Primary quality is completion correctness. Primary efficiency is useful tokens per **actual** cartridge byte and calibrated total latency; HOST GPU t/s is secondary. Record integer arithmetic, projected PI, RSP/CPU compute, attention, sampling and overlap separately. Predictions remain ANALYTIC until calibrated; HOST measurements remain HOST.

**Take-forward rule (all required):**

1. On the fixed evaluation split, paired 95% confidence-interval lower bound for diffusion-minus-AR completion correctness and copy/structured accuracy is ≥−2 percentage points; no clear collapse in compile/syntax or diversity. If underpowered or the AR baseline is uninformative, result is inconclusive.
2. Useful tokens/full forward including cache builds and EOS waste ≥2, with a quality-preserving operating point. Additionally report whether near-K1 at M≥2 is attained; do not infer it from a high nominal B.
3. Actual traced bytes/useful token ≤80% of the **best** quality-matched AR+draft/MTP baseline, with explicit expert union, loop reload and all head/Engram traffic.
4. A calibrated conservative end-to-end cost estimate is ≥1 t/s and ≥1.25× the best AR acceleration control, and the complete peak-live RDRAM ledger fits ≤8 MiB including runtime buffers. If calibration is unavailable, this criterion is unknown and implementation selection remains deferred.
5. Repeat the leading branch/control comparison within the reserved budget. Preserve both seeds and uncertainty; do not select on a single favorable sample.

A strict-RDRAM advantage can motivate redesign even without the speed rule, but needs a distinct fully costed architecture and task-quality comparison; no such advantage is established here. Passing the small sparse screen warrants a separately scoped approximately 90M architecture replication and calibrated hardware evaluation, not an N64 result claim. Failure or inconclusive quality/bytes at the cap returns diffusion to analysis-only.

**Exact next step:** review this clarified sparse-only design. When a separate execution assignment exists, pin the sparse architecture/export and existing LFM2.5 teacher/student tokenizer/data revisions, complete the architecture/tier-placement audit, obtain and hash a fresh WRX admission snapshot, then run only the tokenizer/mask/cache audit and 1,000-step budget calibration before the matched screen. The current research assignment launches no GPU work.

## 7. Residual list and verification

**UNCLEAN residuals:** the small sparse student/export has not been implemented or audited; its tier placement and active traffic remain hypotheses. Literature pretraining/benchmark overlap is unknown; no clean-data claim. Local teacher/student/data revisions were not accessible or resolved. No new training corpus was consumed or audited. The supplied 5 MB/s rung and RSP tile timings were not reproduced. Active expert unions, loop residency, exact attention/GQA configuration, Engram masked-state semantics, cache finalization and complete peak allocation remain unmeasured. INT4/Q6 denoising quality and confidence calibration are unknown. Source results differ in tokenizer, context, corpus, compute, sampler, precision and metric.

**Artifacts:** task-owned files under `research/sco143/`: this report, `cost_model.py`, `cost_model_output.json`, `cost_table.csv`, and verification/hash receipts. The issue document `report` is the review deliverable. No canonical Tensor64 repository source was inspected or changed; pre-existing concurrent workspace files are preserved.

**Commands:** primary-source web search/open/find; `/opt/homebrew/bin/python3 research/sco143/cost_model.py`; JSON/CSV and report checks; SHA-256 manifest; `/opt/homebrew/bin/git add research/sco143`; path-limited commit. Exact commit/hash receipt accompanies this report in the issue document.

**Test result:** arithmetic script contains 12 assertions covering acceptance limits, cache/head sizes, MoE union and pass accounting; 13 cost rows generated. Nine additional artifact checks verify coverage and table consistency. A staged whitespace check initially detected CSV CRLF endings; the generator now emits LF and the check was rerun. These validate arithmetic and artifact consistency under assumptions, not the assumptions or Tensor64 behavior. No inference/training, GPU admission, emulator, physical-console run or end-to-end timing was performed. No spend, firmware, voltage or power-cycle action.
