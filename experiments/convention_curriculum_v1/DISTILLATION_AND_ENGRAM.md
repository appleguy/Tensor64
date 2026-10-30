# Distillation and Engram-directed education: decision and bounded tests

Updated 2026-10-30. This extends the existing convention education, not a new mission, agent or trainer. Current Project is Tensor64; Mission outcomes and native slices remain in PROJECT_MISSION_SLICES.md. SCO-309 owns examples/targets; SCO-302 owns matched student comparisons; SCO-301 owns teacher-vocabulary qualification. No paid inference, speculative new model load, custom teacher quant, GPU reservation or approval layer is introduced.

## Recommendation

Use distillation deliberately rather than assuming tiny size makes it useless. Separate three roles: a strong instruction model authors/criticizes source-grounded short examples; a qualified exact-Base teacher provides existing next-token target controls; an optionally curriculum-adapted 16K teacher can become the behavior-aligned logit teacher if it actually improves student learning. The teacher does not need MoE/Engram or the same architecture as the student. Do not silently replace the existing exact-Base benchmark checkpoint with an instruction-tuned model and attribute differences to quantization.

Teacher sequence: preserve original Base reference -> confirm vocabulary healing on held-out shared bytes and exact special tokens -> make a separate small curriculum-adapted copy, with a broad-language rehearsal component -> freeze a selected checkpoint -> score diverse training-role examples -> train matched small students. This is a hypothesis to compare, not a requirement that stalls ready data or scoring. Existing unadapted Base and pure hard-target training remain controls. Use the same vetted TRAINING corpus/fact families for teacher adaptation and student education; never let either learn the held-out question/source answers. Sharing training data is ordinary distillation, not automatically leakage; evaluating on their training facts as if they were unseen is leakage. A known-fact/new-wording diagnostic is useful but must be labeled as such, separately from source-disjoint new-fact generalization.

A base model is a reasonable language/factual-scoring baseline. For final short question-answer behavior, an instruction-trained or modestly task-adapted teacher is the more directly aligned candidate. This is a recommendation, not a theorem that every instruct checkpoint teaches better. The existing strongest local instruct model can author correct concise labels without retraining it; vocabulary adaptation and light style/instruction tuning concern the efficient scoring teacher, not necessarily the expensive author. If the Base teacher assigns low probability to a vetted fictional Ultra identity, retain the hard correct target rather than teaching its identity-denial prior. Do not use retrieved source passages in teacher scoring but not student input unless running a separately specified privileged-context distillation experiment.

## The 16K qualification is exact, not a vocabulary-size label

Both teacher and student must have the same tokenizer bytes, token-to-ID mapping, added/special tokens, input templates and predicted-prefix semantics for direct token KL. Two different 16K vocabularies are NOT aligned. The existing Lightning-derived student tokenizer and LFM-derived 16K teacher are not automatically interchangeable. If the current student cannot migrate, keep the qualified cross-tokenizer projection until both models genuinely share the same tokenizer. Healing to smaller vocabulary is not instruction tuning and is not factual validation.

After exact alignment, compare softened distributions on the same teacher-forced contexts; compute loss only on the intended target spans, including correct endings. Preserve the hard source-checked target term, top-k/tail mass and exact cache identity. Start with the existing stable CE-plus-KL baseline; tune KD strength and temperature only on appropriate development data. A temperature change cannot be reconstructed exactly from top32 probabilities plus one aggregate tail bucket without additional tail assumptions. Pin/recompute targets as appropriate instead of pretending a renormalized top32 is the full teacher distribution.

Do not transfer teacher-only expert IDs, reasoning traces, hidden vectors or arbitrary latent dimensions directly into the student. Token distillation is architecture agnostic; internal-feature matching is a separate objective and compatibility experiment. A later small student-generated-prefix rescore can target mistakes at deployment-like contexts, not require a new variable-thinking feature.

## Engram is learned lookup, not an explicit fact database

Inspected source: experiments/t64_quality/engram_v2.py, SHA256 74531b29ebaf1cb5ddcd54aa5267cfe23c7538b2993a262e7fbaa1be58828ced. It normally hashes two- and three-token suffixes with independent heads, reads learned table rows, applies key/value projections and a hidden-state-dependent gate, then adds the result to the residual stream. Current run configuration must still be checked before assuming these defaults. The original research's token canonicalization is not silently present in this local implementation. Exact tokenizer and causal hash identity matter.

A prompt saying STORE_IN_ENGRAM cannot direct gradients or choose a physical table row. A special training-only delimiter can instead teach an association that fails under natural visitor questions. Use sidecar fields such as fact_id, canonical_entity, lexical_anchor_proposals, supported relations, source/family IDs, question variants and diagnostic intent; the trainer, not the author model, controls parameter groups. Do not feed these sidecar fields into the student's prompt.

The useful data hypothesis is stable natural names and relations in varied complete sentences, with entity/relation information before the target fact, plus paraphrases, contrastive contexts and ordinary visitor QA. Proposed strings must be passed through the actual tokenizer and hash function before claiming particular row coverage. Two/three TOKENS are not two/three words. Increasing n-gram order or adding semantic keys is an architecture/runtime change, not a prompt trick.

The new prompt prompts/10_engram_fact_views.md produces source-bound fact-view proposals. It does not declare source approval, split changes, row addresses, gradient routing or accepted model answers. Those proposals still enter the existing question/QA/critic/tokenizer export route.

## A real memory-focused phase is plausible

Default remains joint learning of the core, experts, router and memory branch. Compare it with a bounded memory-focused interval after useful language behavior exists:

1. Start two copies of the same usable student checkpoint and fixed token/table mapping.
2. Control: joint update on the same factual-plus-rehearsal examples.
3. Challenger: freeze core/expert/router/head parameters temporarily; train Engram tables PLUS its key/value projections and gate/normalization parameters. Frozen downstream layers must still propagate gradients to the memory; parameter freezing is not wrapping the entire continuation in no_grad.
4. Finish with matched short joint rehearsal so the model uses the acquired information in natural dialogue. Count equal supervised positions and log compute separately. Do not mask out or weaken the competing arm's data to manufacture a memory win.
5. Evaluate known taught facts in unseen wording, source-disjoint facts/combinations, contradictions, proper names versus generic answers, and free-form ending/voice. Measure table/readout gradient norms and actual row parameter changes. A high gate or touched-row count is not proof that useful facts were stored.
6. For a causal contribution check, compare the same trained model with memory disabled or the relevant fetched rows perturbed, and distinguish this from a separately retrained no-memory baseline. Verify the backbone weights stayed fixed during the focused phase. Shared hash collisions and shared projection updates can affect other contexts; do not claim perfect compartmentalization.

### Verified implementation trap

A CPU-only synthetic canary using the exact local EngramV2 source was run on native Windows PyTorch 2.11.0+cu128, with CUDA unused. Its value projection is zero-initialized for an identity startup. With only table rows trainable and that readout frozen, three updates produced table-gradient L1=0 and parameter change=0. With the entire memory branch trainable, the first value-projection gradient was nonzero and table gradients became nonzero on the second update. Six assertions passed. Source code and actual student/teacher weights were not changed.

Private result: `/Volumes/NVM/Paperclip/ops/convention-curriculum/engram_gradient_probe_20261030.result.json`. This proves gradient connectivity in a small random CPU fixture, NOT fact retention, improved language quality, teacher adaptation or a successful trained student. A mature nonzero readout may permit table-only updates, but that too needs an explicit actual-checkpoint gradient check.

## Minimal comparisons, not a giant grid

Teacher pilot: identical checked data and student initialization, with hard-label-only versus the existing healed/unadapted scoring teacher versus a modest curriculum-adapted teacher. Match teacher/student tokenizer semantics; measure generated accuracy, coherence, stopping and persona rather than selecting on teacher KL alone. Only add an off-the-shelf instruct-teacher arm when it offers a concrete compatible path; preserve the Base-only lineage/control and exact professional-quant policy.

Then with the chosen teacher, compare joint student education versus the brief memory-focused interval plus joint rehearsal. Use existing paired-seed infrastructure and source-group splits. Keep null/negative outcomes. This isolates teacher benefit from memory-allocation benefit instead of changing curriculum, precision, architecture and routing simultaneously.

## Research evidence and limits

- Baby Llama, Timiryasov/Tastet 2023, arXiv2308.02019: distills teachers trained on the same small BabyLM corpus into a58M student, better on its reported benchmark suite than the matched nondistilled model. Restricted language tasks, not proof of Tensor64 convention quality. https://arxiv.org/abs/2308.02019
- MiniLLM, Gu et al., ICLR2024: instruction-finetuned teachers and generative distillation on120M–13B students; a base checkpoint origin does not mean an unadapted base must be the final conversational teacher. Reverse-KL/on-policy machinery is a distinct experiment, not a direct substitute for offline top-k KL. https://arxiv.org/html/2306.08543v4
- GKD, Agarwal et al., ICLR2024: teacher feedback on student-generated prefixes helps distribution mismatch in studied tasks. https://arxiv.org/abs/2306.13649
- Distillation Scaling Laws, Busbridge et al., ICML2025: useful teacher/student compute allocation depends on whether teacher training cost is already paid and how many students reuse it. Not a calibrated GPU-hour estimate for this project. https://proceedings.mlr.press/v267/busbridge25a.html
- On Teacher Hacking, Tiapkin et al., ICML2025: improved teacher matching can diverge from the intended distribution; diverse data mitigates it in their controlled setting. https://proceedings.mlr.press/v267/tiapkin25a.html
- Engram, Cheng et al., January2026: deterministic n-gram lookup, contextual gate, separate table optimizer; main scaled results are vastly larger than this tiny model. The paper does not establish a special Engram-writing format or a mandatory memory-only curriculum phase. https://arxiv.org/html/2601.07372v1

These are research results at their own scale. The teacher/phase choices here are proposed Tensor64 experiments. No large model, new teacher training run, memory-focused student run or GPU job was launched by this note.
