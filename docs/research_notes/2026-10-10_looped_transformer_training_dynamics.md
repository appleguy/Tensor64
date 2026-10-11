# Tensor64: Looped Transformer Training Dynamics, Stability, and KV Semantics

**Research date:** 2026-10-11 (America/New_York)  
**Scope:** 2023–2026 evidence, from-scratch 3–4-pass depth recurrence for N64-class edge decoder LMs.  
**Status:** Research synthesis and falsifiable training plan, not an empirically verified Tensor64 quality result.  
**Prior art:** [2026-10-10_looped_recurrent_transformers.md](2026-10-10_looped_recurrent_transformers.md). This is a focused supplement; the prior report is not overwritten.  
**Primary candidate:** T64-Loop-3x4-Res (K=3 physical layers, R=4 passes; effective depth 12), d=512, GQA 8Q/2KV, d_head=64, SwiGLU 1024, tied 4096-token embeddings, INT4 deploy.  
**Evidence labels:** [P] primary empirical/theoretical publication; [X] author preprint/website not yet independently reproduced here; [H] Tensor64 hypothesis/proposed ablation; [M] arithmetic/implementation invariant.

## 0. Executive conclusion and deltas from baseline

**Recommendation:** Keep the 3x4 resident candidate as a *hardware* hypothesis, but do not freeze the training recipe or promise higher quality / 4.48 tok/s until matched-budget experiments. Start with **fixed R=4 from the beginning plus R-mixed training** as the primary training candidates; treat a gradual 1→2→3→4 ramp as an ablation, **not** the evidence-based default. Use full differentiation through all four passes. Begin with per-virtual-layer KV, which is the functional reference, and test compact sharing *after* verifying both trained-for-sharing and post-hoc variants.

Five material corrections to the Oct 10 baseline:

1. **Residual scaling error:** 1/sqrt(2R) equals **0.3536** at R=4 and **0.4082** at R=3, *not* 0.707. Also, depth-based scaling is initialization/variance engineering, not a proof that gradient norms or Jacobian singular values are controlled. For K=3, R=4, two branches per layer, a per-branch convention based on all 2KR=24 residual branches gives 1/sqrt(24)=**0.2041**, a separate design point. Do not silently interchange these conventions. [M]
2. **No published optimal 1→4 curriculum:** Yang et al. [2] progressively shift their truncation/loss window for algorithmic regression but report scheduling generally has limited impact. Huginn [4] samples depth during training; Ouro [7] trains four loops; neither validates the baseline's arbitrary 0–20% / 20–50% / 50–100% stage boundaries. [P]
3. **Step conditioning is contested:** Huginn specifically reports explicit current-step-conditioned operators interfered with path independence and test-time depth extrapolation, while 2025 relaxed recursive models motivate depth-specific specialization. Step vectors and AdaLN are hypotheses requiring direct ablation, not guaranteed anti-collapse devices. [P]
4. **Independent KV is the correctness baseline, not a universal optimum:** MoR [8], Huginn [4], and Oct 2026 fixed-point research [13] report viable shared-cache variants in trained or favorable regimes. Which one wins at R=4 and T<=460 is unmeasured. [P/X]
5. **Memory error in the baseline:** a 4096×512 tied INT4 embedding is **1.000 MiB before scales**, not 0.70 MiB. 6,684,672 core INT4 weights occupy **3.188 MiB before scales**, not 3.34 MiB in binary units. See §5 for the corrected RAM ledger. 512-token full virtual KV slightly exceeds the example 8 MiB ledger. [M]

2026 evidence adds a caveat: recurrence is not equivalent to extra unique parameters. Schwethelm et al. [11] fit an iso-depth recurrence-equivalence exponent ~0.46 in their evaluated regime (and report truncation worsening it); this number must **not** be extrapolated uncritically to 9M-parameter INT4 Tensor64. Loopie [10] and SMELT [12] demonstrate promising *different* loop topologies with MoE and much larger models, not a result for Tensor64's tiny dense core.

## 1. Architecture taxonomy and experiment boundaries

For a physical transformer core F with K unique blocks, let:

\[
h_{r,0}=h_{r-1,K}, \qquad h_{r,k}=F_{\theta_k}(h_{r,k-1};\ \mathrm{context}),\quad r=1,\ldots,R.
\]

The stored parameters are those of K blocks; the executed depth is KR. At R=4, K=3, the basic model-loop applies **1→2→3→1→2→3→1→2→3→1→2→3**.

| Topology | R=4, K=3 block order | Hypothesis / drawback |
| --- | --- | --- |
| **Model-loop**, Tensor64 baseline | 123 123 123 123 | Repeated multi-operation refinement, full cross-core hidden mixing; weights resident, no PI cost during decode |
| **Layer-loop**, Loopie-style | 1111 2222 3333 | Immediate reuse/locality; less heterogeneity per shared block; distinct inductive bias; Loopie evidence comes from large sparse MoE [10] |
| **Middle-loop / sandwich** | unique prelude → shared middle ×R → unique coda | Input/output geometry distinct, but unique envelope costs resident RAM; supported by Huginn [4], Hyperloop [14], SMELT [12], and Part I [15] |
| **Adjacent sharing** | e.g. 11 22 33 ... | MobileLLM-LS duplicates adjacent layers with shared weights; paper reports +0.7/+0.8 percentage points for 125M/350M models, **not** a 9M estimate [3] |

**Do not conflate** model-loop vs layer-loop vs token-time recurrence (which reads prior-token states) or external agent-style recursive prompt calls. The formal autoregressive training and cache contracts differ.

Controls: equal unique parameter bytes; equal token data/order; equal optimizer and precision; **report both equal optimizer steps/tokens and equal total training FLOPs**; equal target R=4 evaluation compute; identical tokenizer/context length; at least 3 seeds for final candidates. A 12-unique-layer model and a 3x4 model may be compared at the same executed depth, but they are *not* parameter matched.

## 2. Backpropagation through depth: mechanism and controls

Let a single **pass** (the entire K-block core) be \(h_{r+1}=F_\theta(h_r,x)\), and define \(J_r=\partial F_\theta/\partial h_r\), \(B_r=\partial F_\theta/\partial\theta\). For loss only on terminal state:

\[
\frac{\partial \mathcal L}{\partial\theta}
=\sum_{r=0}^{R-1}
\left(\frac{\partial \mathcal L}{\partial h_R}
\prod_{j=r+1}^{R-1}J_j\right)B_r.
\]

Empty products equal identity. Every reuse contributes a gradient; treating the repeated copies as separate trainable parameters is incorrect. The **singular values** of Jacobian products, not just eigenvalue magnitudes or spectral radius of one weight matrix, drive non-normal transient amplification or vanishing.

For a residual sublayer \(z^+=z+\alpha f(\mathrm{RMSNorm}(z))\),
\(J=I+\alpha J_fJ_{\rm norm}\).
A crude spectral-norm bound is

\[
\left\|\prod_i J_i\right\|_2
\le \prod_i (1+|\alpha_i|\|J_{f_i}J_{\rm norm,i}\|_2),
\]

which can still grow even with \(\alpha=1/\sqrt{2R}\). Conversely aggressive scaling can make added passes nearly identity, causing **recurrence under-utilization** despite stable gradients.

### 2.1 Stability treatments: hierarchy

| Treatment | Candidate setting | What it does / does not prove | Priority |
| --- | --- | --- | --- |
| Full BPTT | all 4 passes, train in BF16; FP32 reductions/norms | Short chain: avoids truncated-gradient bias, lets earlier passes learn; checkpoint activation memory if needed | **P0** |
| Normalization | pre-RMSNorm; **sandwich RMSNorm** (norm after attention and FFN residual too) in controlled ablation | Huginn's successful large-scale configuration needed sandwich; not proof it is optimal for 9M [4] | **P0** |
| Residual init | α=1.0 with scaled output projection vs explicit α=1/sqrt(2R)=0.3536; third α=1/sqrt(2KR)=0.2041 | Compare equal early-state RMS and Jacobian behavior; no automatic convergence guarantee | **P0** |
| Output projection init | small W_O, W_down scales; depth-aware effective-layer initialization | Huginn initializes output matrices proportional to inverse effective depth [4] | **P0** |
| Gradient clipping | global grad L2 cap 1.0; ablate 0.5; log preclip norm and clip fraction | Catches large updates, **not** vanishing gradient or representational collapse | **P0** |
| LR/warmup | LR sweep, warmup, stability monitor | Huginn's 2025 successful run reduced peak LR after failures [4]; no single transferable LR | **P0** |
| Per-token input reinjection | \(h_{r+1}=F_\theta(h_r+\lambda e(x))\) or learned small adapter | Improves input-conditioned fixed-point learning [2,4,15]; check scale and extra bytes | **P0/P1** |
| Spectral bound | apply spectral-norm or power-iteration regularizer to selected W_O/W_down, not all Q/K/V indiscriminately | Bounds *individual maps* only; attention softmax, RMSNorm, residual sums still contribute to full Jacobian | **P2**, only on observed explosion |
| Orthogonal injection | remove state component along input before reinjection | New Oct 2026 preprint reports better PPL [13]; additional implementation/compute cost, not validated at tiny scale | **P2** |
| Truncated BPTT | last 1–2 passes only | Mainly a memory/speed tradeoff; Schwethelm [11] finds lower recurrence-equivalence exponent than full gradients | **Not default** |

**Why 0.1 weight decay is not spectral control:** weight decay does not constrain the maximum singular value, the attention Jacobian, or dynamical Lyapunov behavior. Spectral regularization is an optional intervention only after pathology is measured.

### 2.2 Required failure detectors

At 100-step cadence (every step for first 500), log:

- CE/PPL at R=1,2,3,4 and, **diagnostic only**, R=5,6,8; warn if R4 fails to improve over R2 or if extra depth is destructive.
- \(c_r\): mean off-diagonal cosine similarity / Pearson correlation **between token positions** in post-pass hidden vectors. Rapid correlation→1 is hidden-token collapse (Huginn bad run 1 [4]).
- \(\Delta_r=\|h_r-h_{r-1}\|_2/(\|h_{r-1}\|_2+\epsilon)\), per-pass hidden norm/RMS, entropy of logits, prediction changes, and sample-to-sample activation diversity.
- Per-pass \( \|\partial L/\partial h_r\|_2 \), per-block shared weight gradient norms and accumulated gradient contribution. Inspect first/last ratios and clip rate; record NaN/Inf and attention logit range.
- \(D_r= {\rm KL}(p_R\parallel p_r)\) or symmetric KL at a **common LM head**; report *held-out* CE(r). Low \(\Delta\) plus unchanged CE across R means early fixed-point/ignore-loop, not a success.
- Per-token task-specific convergence, including path-independence: run two distinct initial states and measure terminal state / logit agreement. A deterministic zero-initial-state model may not need this property if R fixed at 4.
- Optional randomized finite-difference **JVP/VJP norm probe**, 1–2 power iterations on full transition Jacobian via autodiff for a small calibration batch; avoids assuming W spectral norm equals recurrent J norm.

Three failure modes must be named separately: (i) exploding or vanishing backpropagated gradients; (ii) identical representations across tokens; (iii) the model learns to ignore the recurrent state or converges at R=1, making later compute wasted. Huginn documents (ii) and (iii) as **distinct** training failures [4].

### 2.3 Minimal reference pseudocode

~~~python
def forward(tokens, R, shared_core, embed, lm_head, step_mode="none"):
    e = embed(tokens)
    h = e                       # optional: separate state with trainable adapter
    h_by_pass = []
    for r in range(R):
        z = inject_input(h, e, r)  # ablate off vs scaled additive/adapter
        for k, layer in enumerate(shared_core):
            z = layer(z, virtual_layer=(r, k), depth_condition=step_mode)
        h = z
        h_by_pass.append(h)
    return [lm_head(norm(s)) for s in h_by_pass]

# Teacher-forced training, initial reference uses virtual-layer KV and R=4.
logits = forward(batch, R=4, shared_core=core, ...)
loss = CE(logits[3], labels)
loss.backward()  # all passes, one shared parameter tensor per physical block
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
~~~

Pseudocode requires correct causal masks and virtual-KV handling; it is NOT an executable implementation or verified RSP kernel.

## 3. Progressive unrolling: evidence versus proposed curriculum

**What literature actually establishes:**

- Yang et al. 2023 [2] train looped GPT-2-style in-context regression, inject the original prompt at every iteration, supervise a window of iterations, and sometimes progressively increase the maximum unroll index \(b\). They explicitly note that the schedule **does not significantly change outcomes in general**. Task = synthetic regression, not micro-LM cross entropy.
- Huginn 2025 [4] trains with randomly sampled depth from a lognormal–Poisson depth prior, using the **last 8 steps** for truncated gradients at a very large mean depth ~32. For R<=4, that memory-saving truncation is unnecessary.
- Ouro 2025 [7] uses 4 recurrent steps and a learned allocation objective, demonstrating feasibility but not proving a shallow-to-deep startup is superior.
- Kapl et al. 2026 [9] connect depth-growing and looping, particularly middle-block growth and reasoning with high-quality cooldown data. Growth and looping are complementary, not identical.
- Schwethelm et al. 2026 [11] find that naive more looping has significant marginal cost at matched training compute and that shortened BPTT can hide lower recurrence quality.
- Huang et al. Oct 2026 [13] report that training fixed at one depth can weaken cache sharing, whereas a learned, entropy-regularized depth prior improves the quality/cache tradeoff on larger models. This is fresh, unreplicated evidence.

**Tensor64 candidate schedules, measured against the same TOTAL backward/forward FLOP budget:**

| Arm | First 20% | Next 20% | Next 20% | Final 40% | Interpretation |
| --- | --- | --- | --- | --- | --- |
| A: Fixed4 control | R4 | R4 | R4 | R4 | full-depth from scratch; primary control |
| **B: Mixed-R primary** | R~{2,3,4}: .1/.3/.6 | .1/.3/.6 | .1/.2/.7 | R~{2,3,4}: .05/.15/.80 | stochastic depth for robust multi-R representations, R4 remains emphasized |
| C: Ramp ablation | R1 | R2 | R3 | R4 | tests requested progressive 1→4; not claimed optimal |
| D: Ramp+rehearsal | R1/R2 | R2/R3 | R3/R4 | R2/R3/R4 | protects R1/R2 abilities, checks transfer |
| E: Fixed4 + auxiliary | R4 | R4 | R4 | R4 | terminal CE plus low-weight intermediate CE, anneal λ to 0 |

Use R sampling **once per batch** initially for efficient kernels, but balance actual counts and report average executed layers. Arm B probabilities are [H], not from a cited paper. R1 and R2 represent shallower functions; loading R4 weights after long R1-only warmup can require a fresh LR warmup and can bias the model to ignore the loop. The R=3 stage is often omitted in informal recipes; include it if evaluating a literal 1→4 curriculum.

Suggested first-pass training budget [H]: pilot ~20k optimizer steps or an equivalently defined fixed-token/FLOP budget, at least 2 seeds for triage, 3+ for finalists; evaluate on exactly the same held-out splits every 1k steps. If training throughput is uneven, standardize **tokens, total executed-block FLOPs, and optimizer step count** in separate views. Do not compare only at a fixed wall clock or final R4 loss.

### 3.1 Auxiliary training losses

For logits \(\ell_r\) after each completed pass and standard causal next-token labels:

\[
L=(1-\lambda)\,\mathrm{CE}(\ell_R,y) + \frac{\lambda}{R-1}\sum_{r=1}^{R-1}\mathrm{CE}(\ell_r,y).
\]

Start λ ∈ {0, 0.05, 0.15}, then linearly anneal to zero by 70–85% of training [H]. This supplies early-pass supervision but may force premature fixed-point convergence; retain terminal-loss-only as the comparison. Alternative self-distillation \( \mathrm{KL}(\mathrm{stopgrad}(p_R)\|p_r)\) can train earlier exits but risks collapse without proper temperature/weight. The 2026 LT2 [16] conversion work explores loop-wise supervision schedules in distillation, not proof that this setup wins from scratch at 9M.

A 5–10% math/code/symbolic reasoning cooldown **after** stable general LM learning is [H], encouraged by Kapl [9] and Ouro [7] but test against a general-data-only control. Do not treat extra CoT data or an RL stage as mandatory.

## 4. Step embeddings and symmetry breaking

**Symmetry claim requires care:** the recurrent *weights* are identical, but the input activations to each pass differ. There is no mathematical necessity for an explicit step embedding to make pass 2 distinct from pass 1. Input-conditioned stable iteration may actually benefit from a time-invariant operator [2,4].

| Mode | Formula / memory at K=3,R=4,d=512 | Expected upside | Risk / evidence |
| --- | --- | --- | --- |
| No step signal + input reinjection | \(h_{r+1}=F(h_r+\lambda e)\); 0 step-table bytes | stationary iterative solver; best for R extrapolation | may settle too early [2,4] |
| Sinusoidal depth | \(h\leftarrow h+\eta P(r)\); ~0 stored params if generated | differentiates steps without table | phase adds dynamic forcing; no tiny-LM quality evidence |
| Learned additive pass vector | \(h\leftarrow h+\eta e_r\); 4×512 parameters = 2,048; 4KiB INT16 or 8KiB FP32 | inexpensive finite R=4 specialization | shifts each iteration's fixed point; less robust for R>4 [4] |
| Per-(r,k) depth vector | 12×512 = 6,144 params; 12KiB INT16 | strongest independent virtual-layer identity | may memorise depth positions; small physical overhead |
| Pass-conditioned AdaLN/RMSNorm | \(\gamma_r\odot \mathrm{RMSNorm}(h)+\beta_r\); 2×R×d = 4096 values per norm site | multiplicative specialization, distinct scales; inspired by conditional-normalization methods | extra per-pass ops/norm and parameter state; not tested in these papers as Tensor64 configuration |
| Per-pass low-rank delta | \(W_r=W+B_r A_r\), rank small | Bae et al. [6] show viable layer-specific specialization for converted larger pretrained models | extra weights/GEMV, less resident RAM; not demonstrated from-scratch at 9M |

**Recommended ablation order:** none+input injection → learned pass vector with zero/small initialization → fixed sinusoid at small amplitude → AdaLN (only if pass vectors help). Train and test with R4 and optional R5–8; if finite-step quality improves but extrapolation breaks, select based on N64's fixed R4 policy, not abstract extrapolation aesthetics. Measure step vector norms, added parameter bytes, activation RMS, KV behavior, and physical RSP cost. **Do not conflate positional RoPE (token position) with step embeddings (depth position).**

A useful [H] compromise: depth-dependent low-amplitude scale or additive vector, *only* in the first sublayer of each pass, initialized near zero; leave the common recurrent operator dominant. Huginn [4] found explicit step-conditioned operators harmed path independence, a real counterargument against blindly adding AdaLN.

## 5. KV cache: correctness, sharing, memory

For causal autoregressive decode at token t, virtual layer v=(r,k) computes

\[
K_{t,v}=W_{K,k}h^{\mathrm{in}}_{t,v},\quad
V_{t,v}=W_{V,k}h^{\mathrm{in}}_{t,v}.
\]

Even though \(W_{K,k},W_{V,k}\) are shared across r, **the inputs \(h^{in}_{t,r,k}\) generally are not**, so \(K_{t,r,k},V_{t,r,k}\) differ. The independent logical cache indexed by (pass, physical layer, token position) is the exact causal reference.

**Important invariant:** in cached autoregressive decode, each current query at virtual depth (r,k) must see the same *previous-token* K/V for that virtual depth as full-sequence teacher-forced prefill, up to quantization/rounding. Merely using a single physical K/V slot and overwriting it as the loop executes is **not** equivalent, because earlier virtual depths needed by later tokens have been destroyed. Cache mutation also must not affect current-token causality or RoPE position.

### 5.1 Four cache strategies and test conditions

| Strategy | K/V stored | Functional / accuracy status | N64 disposition |
| --- | --- | --- | --- |
| **VIRTUAL_FULL** | K×R independent caches | exact reference for the specified architecture; compare cached vs uncached logits | **P0 correctness** |
| **FIRST_FREEZE** | physical K per token: compute K/V at first pass, reuse on later passes | altered architecture unless trained with same choice; MoR [8] explores first-recursion reuse, reported some quality cost | **P1 train-aware** |
| **MODULO_SLOTS** | physical K×B slots, B<R, recurring overwrite modulo B | *not* exact; later tokens attend to overwritten deeper/terminal keys; Huginn [4] found viable post hoc at large mean R | **P2**, prefer after fixed-point diagnostics |
| **TERMINAL_SHARE** | 1 terminal/deepest cache per physical layer and token | changed causal semantics, may require sequential prefill conversion or distillation; Oct 2026 fixed-point preprint [13] motivates | **P2** |

**Avoid a false equivalence:** a cache-sharing inference mode can have correct *implementation* relative to its new semantics while differing from VIRTUAL_FULL logits. Unit-test (a) uncached-vs-cached equality **within each semantics**; then (b) separately measure deviation and downstream quality against the full-cache architecture. Do not claim bit-exact full-cache equivalence for sharing.

**What literature supports:** Huginn [4] reports modulo cache sharing with small MTBench impact; MoR [8] reports selective recursion-wise and first-recursion KV sharing with small-to-variable degradation, depending on routing and configuration; Huang et al. [13] report a learned depth prior enabling 3× KV reduction without reducing reported downstream average at 1.6B. These are not direct measurements on 8.8M-weight Tensor64. Model-loop, layer-loop, fixed-depth and stochastic-depth trajectories may have different sharing tolerance.

### 5.2 Numeric memory ledger for the Tensor64 3×4 candidate

Assume INT8 K and INT8 V, 2 KV heads × head_dim 64, 3 physical attention layers, R=4, 1 byte/element. Then

\[
b_{\mathrm{kv,token}}=2\,(K R)\,n_{kv}\,d_h =2(12)(2)(64)=3072\;\text{bytes/token}.
\]

And for first-pass-only KV, b=768 bytes/token. No KV scales, padding, score buffers, allocator metadata, DMA staging, K/V alignment, or code overhead included in these cache-only figures.

| T context | VIRTUAL_FULL | FIRST_FREEZE | Saving |
| ---: | ---: | ---: | ---: |
| 256 | 768 KiB (0.750 MiB) | 192 KiB | 576 KiB |
| 384 | 1152 KiB (1.125 MiB) | 288 KiB | 864 KiB |
| 460 | 1380 KiB (1.348 MiB) | 345 KiB | 1035 KiB |
| 512 | 1536 KiB (1.500 MiB) | 384 KiB | 1152 KiB |

Memory ledger [M], with *estimated* OS/video 1.80 MiB and activation/DMA scratch 0.50 MiB from the prior report:
- Core weights: 6,684,672×0.5 = 3,342,336 bytes = **3.188 MiB**, plus a 16-bit scale per 512 weights (26,112 bytes), totaling **3.212 MiB**.
- Tied vocab: 4,096×512×0.5 = 1,048,576 bytes = **1.000 MiB**, plus 16-bit scale per 512 weights (8,192 bytes), totaling **1.008 MiB**. This **corrects** the prior 0.70 MiB claim.
- Full KV T=256: 0.750 MiB; total with 1.8+0.5 overhead = **~7.270 MiB**, leaving ~0.730 MiB unbudgeted.
- Full KV T=460: 1.348 MiB; total = **~7.868 MiB**, leaving ~0.132 MiB unbudgeted; unsafe until real allocations and all scales/buffers accounted.
- Full KV T=512: 1.500 MiB; total = **~8.020 MiB**, over 8 MiB even *before* extra metadata.
- First-freeze KV T=460: ~0.337 MiB; total ~**6.857 MiB**, leaving ~1.143 MiB, but quality must be established.

All quantities are binary MiB where so labelled; firmware and exact libdragon allocation should replace the rough overhead estimate. Weight data pinned in RDRAM removes cartridge PI traffic for weight fetches **if and only if** the complete deployed model and runtime fit. This is an allocation claim, not a speed benchmark. INT4 tile packing, output head GEMV, KV projection quantization scales, and RSP DMEM processing need independent measured latency.

### 5.3 KV implementation invariants

1. Header of each cache: magic/version, topology, R, K, T, precision, n_kv, d_head, slot policy, RoPE base, generation identifier. Assert matching before decode.
2. Sequence-position-major or depth-major layout must be benchmarked against actual RSP SP-DMA access patterns; do not assume byte-minimal = fastest.
3. Tests: random short sequences, teacher-forced full pass vs token-by-token decode in FP32/BF16; tolerance separately for INT8 K/V and INT4 weight simulation; verify at **every virtual layer**.
4. Prefill append boundary, cache eviction/context wrap, odd lengths, and alternating generated/prompted tokens must be covered.
5. For shared strategies, train from scratch with the same semantics and also test post-hoc swap; report relative CE and exact-equality guarantees honestly.
6. Measure question answering, synthetic associative recall, multi-key retrieval, algorithmic state tracking, and long-context recency independently, not just average perplexity.

## 6. In-context reasoning and evaluation

Theory and synthetic demonstrations are **not proof of emergent general reasoning in a sub-10M decoder**:
- Giannou et al. 2023 [1] *construct* looped transformer weights to emulate programmable operations and in-context algorithms; this is an expressivity result.
- Yang et al. 2023 [2] *train* a small looped decoder on synthetic regressions and observe convergence; generalization outside its training distribution has limits.
- Gatmiry et al. 2024 [5] prove learnability for **linear looped** models on in-context linear regression, not arbitrary causal softmax LMs.
- Ouro 2025 [7], Huginn 2025 [4], Loopie 2026 [10], SMELT 2026 [12] supply broader but much larger-model evidence. SMELT's gains on longer samples / more few-shot examples motivate an ICL test, not a guaranteed edge gain.
- RecursiveGPT 2026 [17] is unusually relevant to data-scarce small models, using factorized embeddings and recurrent depth at 10M–100M word budgets; its trained examples are still not interchangeable with 64MB ROM or 4MB model RAM.

**Evaluation matrix** [H]:

| Axis | Task / measure | Go/no-go evidence |
| --- | --- | --- |
| Language | held-out CE, bits/byte, short text generation; 256/384 context | R4 vs dense unique-param-matched, depth-matched, compute-matched |
| Factual | entity–attribute QA, parametric recall, unseen compositions | expose if recurrent compute cannot substitute unique knowledge parameters |
| In-context | linear/ridge fitting, few-shot maps, copy/lookup, dictionary tasks | R1/R2/R3/R4 performance curves; fresh seeds/tasks |
| Iteration | parity/state transitions, multi-hop composition, arithmetic carry | check genuine R-sensitive gains, not shortcut memorization |
| Robustness | corrupted context, OOD example count, length shifts | identify fixed-point overfit and R5–8 divergence |
| Deploy | RSP cycles/token, PI MB/token, RDRAM peak, cache miss/eviction, precision degradation | independently validate with physical N64; the cited research provides no measured Tensor64 score |

**Selection metric:** choose Pareto frontier on *(quality, bytes resident, actual milliseconds/token at T=256 and T=460)*, plus knowledge/ICL acceptance floors. R4 should only displace R2 if its quality gain pays for ~2× core application latency. Fixed decoding depth is perfectly acceptable: do **not** require monotone improvement beyond trained R if that is not a product goal.

## 7. Dispatchable experiment sequence and thresholds

**E0 (correctness, before training):** one randomly initialized FP32 shared 3-layer model, R∈{1,2,3,4}; training forward = autoregressive uncached reference = cached decode to tolerance; compare shared-gradient accumulation to untied duplicate parameters tied by identical values; finite-difference checks. INT8 KV and INT4 QAT emulation separately after FP32 correctness.

**E1 (stability):** 4 architectures/normalizations × 2 residual-init conventions × 2 seeds on same tokenizer/data slice. Abort/review on NaN/Inf, clip fraction >20% persistently, token correlation >0.98 across most samples, or R4−R2 held-out CE improvement ≤0 after sufficient pretraining. Thresholds are *pilot heuristics*, not literature values. Log R1..8 curves. If unstable, LR and norm before spectral penalty.

**E2 (curriculum):** top E1 configuration; fixed4 vs mixed-R vs ramp vs ramp+rehearsal. Primary result is paired seed mean of final R4 held-out CE, exact training FLOPs and reasoning eval; differences below seed variability are no decision. Keep optimizer warm-up fair.

**E3 (step ablation):** no step vs learned additive vs sinusoidal vs AdaLN; ensure R4 equal training FLOPs and account parameter/compute overhead. Require improvement in held-out R4 CE *or* materially better ICL at unchanged CE; record R5+ behavior.

**E4 (KV):** VIRTUAL_FULL exact reference, FIRST_FREEZE trained-for, FIRST_FREEZE post-hoc, MODULO_SLOTS with B=2, B=3 where applicable. On T256 and T460, measure end-to-end prefill, decode, numerical divergence, multi-key recall, and full-RDRAM peak. Do not select on CE alone.

**E5 (native low-bit):** fake-quantize *shared physical weights* consistently on **every recurrence** at train time (same quantized tile in all passes); calibrate per-tile INT4 scales, saturation, RSP rounding, INT8 cache quant. Training QAT schedule vs PTQ is separate research lane; do not assume QAT only in last 15% works best. Compare float teacher against emulated INT4+INT8 and physical readback.

**E6 (hardware gate):** exact model+cache+stack+framebuffer memory map at T256,384,460, full decode correctness and cycle profile, **one PI load per model startup, not per recurrent pass**. Reject candidate if memory actually exceeds 8 MiB, if R4 quality fails materially against R2, or if cache sharing yields unacceptable recall regression. Throughput values in prior report are idealized rooflines, not guarantees.

Minimum reproducible artifact per run: config hash, git commit, dataset shard hashes, seeds, optimizer state, trained R distribution, total tokens, estimated+measured FLOPs, train loss/CE-by-R, hidden correlation, norm/gradient traces, validation tasks, model byte breakdown, full/cached/shared KV parity, RSP profiler trace. No physical production ROM must be modified for training experiments.

## 8. Literature map, status, and limits

### Primary 2023–2026 references

1. **Giannou, A., et al. (2023).** *Looped Transformers as Programmable Computers*. ICML 2023, PMLR 202, 11398–11442. https://proceedings.mlr.press/v202/giannou23a.html  [P; constructive expressivity]
2. **Yang, L., Lee, K., Nowak, R., Papailiopoulos, D. (2023).** *Looped Transformers are Better at Learning Learning Algorithms*. arXiv:2311.12424. https://arxiv.org/abs/2311.12424  [P/X; synthetic ICL training, loop loss windows, input injection]
3. **Liu, Z., et al. (2024).** *MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases*. ICML 2024. https://arxiv.org/abs/2402.14905  [P; adjacent blockwise weight sharing at 125M/350M]
4. **Geiping, J., et al. (2025).** *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171. https://arxiv.org/html/2502.05171  [X; Huginn architecture, sampled depths, failures, sandwich norms, cache sharing]
5. **Gatmiry, K., Saunshi, N., Reddi, S. J., Jegelka, S., Kumar, S. (2024).** *Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning?* arXiv:2410.08292. https://arxiv.org/abs/2410.08292  [X; theory under restricted linear-loop model]
6. **Bae, S., Fisch, A., Harutyunyan, H., Ji, Z., Kim, S., Schuster, T. (2025).** *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*. ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/54d6a55225cebbdc16fbb0e45c5bdf2b-Abstract-Conference.html  [P; converting pretrained large models, not native tiny pretraining]
7. **Zhu, R.-J., et al. (2025).** *Scaling Latent Reasoning via Looped Language Models* (Ouro). arXiv:2510.25741. https://arxiv.org/abs/2510.25741 ; https://ouro-llm.github.io/  [X; scratch pretraining at B-scale]
8. **Bae, S., et al. (2025).** *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation*. NeurIPS 2025. https://papers.nips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html  [P; KV choices with routing, 135M–1.7B]
9. **Kapl, F., Angelis, E., Maile, K., von Oswald, J., Bauer, S. (2026).** *From Growing to Looping: A Unified View of Iterative Computation in LLMs*. ICML 2026, PMLR 306. https://proceedings.mlr.press/v306/kapl26a.html  [P; depth growth and looping]
10. **Gao, Z., Chen, Y., Xiao, Y., Yang, X., Tao, R., Zhou, J., Dai, B. (2026).** *Loop the Loopies!* arXiv:2607.16051. https://arxiv.org/abs/2607.16051  [X; layer-loop MoE, 6B/20B; **not** a general dense micro-LM result]
11. **Schwethelm, K., Rueckert, D., Kaissis, G. (2026).** *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models*. arXiv:2604.21106. https://arxiv.org/abs/2604.21106  [X; recurrence-equivalence scaling sweep, truncation tradeoff]
12. **Wang, S., et al. (2026).** *SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers*. arXiv:2609.01343. https://arxiv.org/abs/2609.01343  [X; middle-loop twice, matched parameters/FLOPs/cache at large MoE scale]
13. **Huang, B., Shi, C., Chen, J., Wen, S., Liu, Z., Xing, E., Ma, X. (2026-10-05).** *Towards Looped Models Done Right, Part II: Rethinking at Fixed Points*. arXiv:2610.06833. https://arxiv.org/abs/2610.06833  [X; **very recent** fixed-point depth-prior, orthogonal injection and cache claims; independent validation absent]
14. **Zeitoun, A., Torroba-Hennigen, L., Kim, Y. (2026).** *Hyperloop Transformers*. arXiv:2604.21254. https://arxiv.org/abs/2604.21254  [X; prelude/middle/coda and hyperconnections, ≈50% parameter reduction at larger scale]
15. **Huang, B., et al. (2026-07-31).** *Towards Looped Models Done Right, Part I: Topology, Input Injection, Recurrent-State Design*. Author technical note. https://ifm-research.notion.site/Towards-Looped-Models-Done-Right-3ade511912ec8128987dfeb7a5580043  [X; controlled from-scratch ablations at 730M+]
16. **Deng, C., et al. (2026).** *LT2: Linear-Time Looped Transformers*. arXiv:2605.20670. https://arxiv.org/abs/2605.20670  [X; loop-wise distillation and hybrid attention, not directly a tiny decoder training curriculum]
17. **Gülbahar, S., Edman, L., Fraser, A. (2026).** *Squeezing More from Limited Data with Recursive Transformers*. arXiv:2608.26973. https://arxiv.org/abs/2608.26973  [X; limited-data small-model pretraining with recurrence and factorized embeddings]

### Definitions only, older literature

18. **Dehghani, M., et al. (2018/ICLR 2019).** *Universal Transformers*. https://arxiv.org/abs/1807.03819  [definition: recurrent application in depth, sometimes adaptive halting].
19. **Lan, Z., et al. (2019/ICLR 2020).** *ALBERT*. https://arxiv.org/abs/1909.11942  [definition: cross-layer sharing in a bidirectional BERT-style encoder; do not transfer GLUE deltas directly to causal decoder].

### Evidence boundaries

No retrieved primary source demonstrates that a **3-layer×4-pass, ~8.8M-parameter, INT4-deployed, INT8-KV, N64-native** model beats a comparable dense model on factual recall or general in-context reasoning. There is no robust published head-to-head ranking of additive learned step vectors vs sinusoidal depth vs AdaLN **at this scale**. All proposed Tensor64 thresholds, curricula, low-bit strategies, cache contracts beyond baseline functional parity, and physical speedups must be treated as experimental hypotheses.

**Bottom line:** Buy cheap depth only when learned *useful* depth survives the full accounting of gradient dynamics, parameter/byte capacity, cache semantics, and physical measured cycles. The best starting experiment is stable full-BPTT R4 vs depth-mixed R training, with recurrent-state/input-reinjection diagnostics, then KV-sharing ablations that are trained and evaluated consistently.
