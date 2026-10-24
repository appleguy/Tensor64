# Tensor64 distillation adversarial audit: turn 6, gradient integrity

**2026-10-24 | Lane M, Models & Quality | Analysis and task-local drafts only.** Read canonical source at /Volumes/NVM/AI_Coding_Projects/Tensor64. Wrote artifacts only under /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-144248-ea9e/. No repository modification, git staging or commit, teacher weights, private data, GPU, other hosts or downloads.

## Executive result: actionable trainer loss defect

This audit finds a concrete implementation hazard separate from the cross-tokenizer semantic problems of turns 1–5. In experiments/t64_quality/kd_loss_v1.py:68–94, **both kd_term and kd_mixed_loss** use the same construction:

~~~python
p_top = torch.exp(got).sum(-1).clamp(max=1.0 - 1e-6)
kd = -(q * got).sum(-1) - tail * torch.log1p(-p_top)
~~~

The maximum clamp is not a gradient-preserving numerical stabilization. Whenever the **student's** mass inside the teacher's top-K set exceeds 0.999999, the tail loss term becomes locally constant; backpropagation loses the full residual-bucket corrective gradient. That can reverse the intended update direction. This bug does not depend on the teacher/student tokenizer mismatch: it also applies to an exact teacher distribution with a single known tail token.

**Observed CPU counterexample:** two student logits [16,0], top-K teacher mass q=[0.8], teacher tail mass t=0.2. Student top probability is approximately 0.999999887 and therefore exceeds the clamp. A NumPy reference matching the source algebra and finite-difference derivative shows old top-logit gradient **−9.00346464e−8**, while a stable bucket CE reference produces **+0.1999998874648**. With gradient descent, the old gradient slightly **increases** an already overconfident top logit, while the correct gradient decreases it to allocate teacher-required tail mass. The full teacher CE derivative coincides with the stable bucket derivative in this two-token setup because the tail contains only one token.

This is a source-matched mathematical and NumPy test, **not an executed torch.autograd integration test**: PyTorch was absent from the Mac's Python environments inspected here. The existing Torch code contains the same clamp expression in both paths, confirmed by AST/source inspection. The actual fraction of Tensor64 training rows that trigger the clamp, and resulting checkpoint impact, remain **unknown**. Do not call it a measured model-quality regression; call it a demonstrated conditional loss-gradient failure requiring a Torch CPU regression test before authorizing further KD.

## Corrections and gaps in turns 4 and 5

1. The finite-tree and support-constrained TV oracles are valid mathematical fixtures for a specifically defined **full student-event target distribution**. They do **not** certify the implemented training gradient, which additionally applies top-K coarsening, independently serialized half-precision mass and a clamp.
2. Turn 5's proposal to pass if TV-upper <= tolerance was too broad without a stated metric. TV can bound **dense CE logit-gradient discrepancy**, but a small TV between normalized targets does **not** imply a small KL divergence, small trained-student NLL change, or superior transfer. KL(p||q) can be unbounded as q assigns vanishing mass to an event with small positive p while TV stays arbitrarily small.
3. The EOS-support certificate's unresolved teacher branch probability U is distinct from excluded cross-tokenizer teacher mass X, projectable mass M and the KD cache's top-K residual student-vocabulary mass t. Their conservation identities apply to different conditionings and should not be combined.
4. The source loss docstring describes top-K truncation as differing from full KL by entropy and omitted within-tail detail. Critically, the **omitted within-tail cross-entropy term depends on the student's own tail distribution**; it is not merely a teacher-dependent constant.
5. The earlier right-extension/identifiability witnesses and the new trainer clamp error are orthogonal. A stable trainer loss does not fix P1 probability semantics, nor does an exact P1 target imply the current trainer computes the correct gradient.
6. The synthetic 8K tokenizer ASCII census remains an *unweighted syntactic hazard*, not teacher probability mass, and earlier source/byte-disjointness plus Q16 power/exposure gates remain open.

## Derivation: stable bucket CE and what clamp removes

Let A be the distinct teacher top-K student IDs and R their complement. Let q_i be top-K teacher masses, t be teacher residual bucket mass, and sum_A q_i+t=1. Student probabilities are s_i=softmax(z)_i; s_R=sum_R s_i. The *coarse-grained* bucket CE is:

~~~text
L_bucket(z) = -sum_{i in A} q_i log(s_i) - t log(s_R)

log(s_R) = logsumexp(z over R) - logsumexp(z over all V)

grad_i L_bucket =
    s_i - q_i                     (i in A)
    s_i - t * s_i/s_R             (i in R)
~~~

The source instead clips s_A at C=1−1e−6 before computing −t log(1−s_A). On the strictly saturated branch s_A>C this tail term is constant, hence its gradient vanishes, and only the first sum contributes:

~~~text
grad_i L_clipped = (1-t) * s_i - q_i,  i in A
grad_i L_clipped = (1-t) * s_i,        i in R

L1 norm of (grad_clipped - grad_bucket) = 2 * t * s_A.
~~~

The L1 identity follows by summing missing top-K correction t*s_i over A and missing residual correction t*(s_i/s_R−s_i) over R. Near s_A=1 this is nearly **2t** regardless of the teacher/event alignment. For t=0.2 the loss implementation alone permits ~0.4 L1 gradient distortion; the failing toy case realizes this approximately. The clamp can also create a kink in the gradient as s_A crosses its threshold.

For an unsaturated 2-logit case z=[9,0], the old and stable bucket expressions match and their finite-difference gradients coincide. For z=[100,0], directly computing 1−s_A is severely ill-conditioned, while computing the residual log-probability as logsumexp of the **masked residual logits** minus logsumexp of all logits is stable even when student residual probability is exceedingly small. Changing the clamp epsilon only shifts the transition and does not solve the underlying cancellation.

### Independent loss of teacher tail detail

Let teacher full-vocabulary target probabilities p_i have residual mass t in R. Write r_j=p_j/t for teacher conditional tail and h_j=s_j/s_R for student conditional tail. Then:

~~~text
L_full(p,z) = L_bucket(p,z) + t * sum_{j in R} r_j * ( -log(h_j) ).

||grad_full - grad_correct_bucket||_1
    = t * ||r-h||_1 <= 2*t.
~~~

The extra CE depends on the student, so bucket CE is not interchangeable with full teacher CE. In a synthetic 3-ID case p=[0.8,0.199,0.001], top-K={0}, two students s_good=[0.8,0.199,0.001] and s_bad=[0.8,0.001,0.199] have identical bucket CE but differ in full teacher CE by **1.0480743553 nats**. Their tail-gradient discrepancy is **0.396 L1** against the conservative bound 2t=0.4. A high top-K hit rate does not detect this distributional swap.

If p_true is the desired **full** student-event target and q is the normalized projected teacher target on the **same event space**, then full CE logit gradients satisfy ||g_p−g_q||_1=2 TV(p,q). With a *correct unclipped* bucket on q, the triangle inequality yields the conservative bound:

~~~text
|| g_correct_bucket(q) - g_full(p_true) ||_1
    <= 2 TV(p_true,q) + 2*t_q.
~~~

An active source clamp adds a further avoidable gradient difference of exactly 2*t_q*s_A relative to the correct bucket objective. This is a **per-position logit-gradient** statement. It is not a bound on parameter gradients, training loss regret, downstream BPB, teacher-versus-student KL or quality. It requires normalized targets, the same event semantics and valid distinct student top-K IDs.

### Quantization and mask caveats

The real cache stores top log probabilities and tail separately in float16. exp(round_fp16(top_logp)) plus round_fp16(tail) can differ from 1. This changes effective gradient weights even if the soft-target bridge and tail-bucket loss are otherwise correct. Validation should report and either reject invalid rows or use a predeclared, measured normalization policy, without silently reclassifying teacher excluded mass X as tail t. Also check duplicate/out-of-range top-K IDs, zero residual student vocab with positive teacher tail, invalid label masks and per-position alignment. The original loss calculates KD expressions even for rows later masked out, so NaN-producing invalid rows deserve particular attention.

## Review-only stable loss patch

Artifact: **turn-6_stable_tail_bucket_review.patch** in this task directory. It is **not applied**. In both kd_term and kd_mixed_loss, it replaces the clipping expression with a shared helper:

~~~python
lse = torch.logsumexp(lg, dim=-1)
top_logp = lg.gather(-1, topi) - lse[..., None]
residual_logits = lg.scatter(-1, topi, float("-inf"))
log_p_rest = torch.logsumexp(residual_logits, dim=-1) - lse
loss = -(q * top_logp).sum(-1) - tail * log_p_rest
~~~

The draft also handles the K==V and tail==0 corner cases and fails closed if positive teacher tail has no finite student residual support. A separate cache/shape validator is still needed for uniqueness, mass closure and finite logits. This is a **correctness-first reference**, not a performance-accepted implementation: masking a full vocabulary allocates/copies an additional B×S×V tensor. The helper's error checks can synchronize GPU execution. Subsequent optimization can benchmark a stable log-sub-exp variant against this masked reference or use a fused masked reduction, but it must retain the extreme-logit gradients. No Torch timing or autograd testing was executed in this task.

The patch was generated **in memory** from current repo source and saved only in the task directory. A full candidate source passed Python ast.parse; git apply --check against the canonical worktree passed **without applying the diff**. The repository file was compared before/after and verified unchanged.

## Deterministic CPU evidence

Artifact **test_tail_bucket_gradient.py** is a standalone, NumPy-only reference exercising eight scenarios. It reads only the public local source for a static AST source-pattern assertion and otherwise runs no torch, model weights, or GPU:

| Scenario | Result | Limitation |
|---|---|---|
| Both source KD functions use clamp | Confirmed in kd_term and kd_mixed_loss | Static source check |
| Saturated top-K gradient | Old ≈ −9.00e−8 versus stable ≈ +0.199999887 | NumPy finite difference, not torch.autograd |
| Unsaturated control | Old and stable derivatives agree | Synthetic two-logit setting |
| Extreme logits | Stable masked residual log-prob remains finite at [100,0] | Float64 NumPy reference |
| Missing within-tail loss | Full CE gap 1.0480743553 nats with identical bucket CE | Synthetic 3-ID distributions |
| Tail gradient error | 0.396 L1 for tail t=0.2, bounded by 2t=0.4 | Synthetic full teacher target |
| Invalid mass/duplicate/empty residual cases | Proposed reference rejects | These guards not yet enforced by repo |
| TV≠KL certificate | KL grows while TV remains ≈0.001 | Analytical constructed distributions |

**Observed: 8/8 CPU tests passed, no unexpected failures.** Raw log: turn-6_cpu_results.txt. Small machine-readable summary: turn-6_numeric_results.json, explicitly recording torch_integration_executed=false. The VENV and system Python on this Mac have no installed PyTorch; do not present this as live Torch numerical validation.

## Recommended freeze amendments and owner handoff

~~~diff
+ M/t64-training: loss-integrity gate BEFORE owner-approved KD restart
+   stable_tail_logprob: REQUIRED
+   torch_cpu_autograd_parity: PENDING
+   saturation_fixtures: [z_top_9, z_top_16, z_top_100]
+   expected_gradient_sign_at_z16: positive_top_logit_grad
+   affected_valid_rows: COUNT_IF student_topK_prob > 0.999999 AND teacher_tail > 0
+   affected_teacher_tail_mass: SUM_PER_VALID_ROW
+   cache_mass_closure: VERIFY_AFTER_FLOAT16_ROUNDTRIP
+   cache_unique_valid_topk_ids: VERIFY
+   matched_CE_baseline: REQUIRED
+   owner_KD_pause: UNCHANGED
+ C/codesign: projection semantics separately qualified
+   cross_tokenizer_P1: APPROXIMATION_UNLESS_PROVEN
+   exact_student_event: PIN_TARGET_AND_COMPLETION_POLICY
+   t_projected_bucket: NOT_U_or_X_or_M
+   gradient_error_budget: 2*projection_TV + 2*topK_tail
+   legacy_clip_extra_error_if_active: 2*topK_tail*student_topK_prob
+ W/runtime: admit any GPU perf/precision test only under owner-controlled queue
+   full_vocab_mask_reference_vs_optimized: PENDING
+   proper torch_cpu_autograd_test: PENDING
+ Q16: original-byte exposure, source-disjointness, paired seeds: STILL_REQUIRED
~~~

**What matters most next:** Move the **conditional gradient defect** into a real PyTorch CPU autograd unit test on an already authorized environment and confirm that both trainer entry points share the expected stable implementation, including masked positions and float16 cache serialization. Count the saturated cases in any **already available, authorized** diagnostic artifacts before projecting training impact. Do not start a GPU training job or lift paused KD by implication. Separately resolve the probability-event semantics and teacher-weighted error of P1, since these mathematical issues persist even after a stable bucket fix.

The previous 25-assumption audit remains a useful map, but now has a more immediately correctable code-level blocker. Completion of a CPU mathematical proof and review-only patch **does not** establish end-to-end training validity.

STATUS: CONTINUE
