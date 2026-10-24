class: writeup
decision: Whether the next Tensor64 pre-registration keeps the Qwen-derived 16K student vocabulary (fallback 12K then 8K) or changes the student vocabulary strategy; t64-codesign applies it to the draft, t64-training freezes it. The owner chose 16K as the design target on 10-23 but wants assumptions questioned.
power: High
over-cap: owner 2026-10-24 ~1:3x PM: "Use 10 dispatches to help the distillation work, question assumptions, go deep, start building, make sure we haven't missed any more modern models"

# Student tokenizer under teacher-selection v3: is Qwen-derived 16K the right choice?

Owner words: "We are not committed to our current tokenizer, design a new one with up to 16K vocabulary with consideration of what will be best for the teacher" (10-23); and 10-24: "question assumptions, go deep".

Facts to start from (repo root /Volumes/NVM/AI_Coding_Projects/Tensor64): docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md (measured boundary coverage: 8K 80.4-81.6%, Qwen-mix 16K 88.1-90.8% across teachers; the 16K row favours Qwen by construction); 2026-10-23_tokenizer_design_packet_v1.md; 2026-10-20_vocab_cost_n64_v1.md (head cost: dense 16K +37.6 ms/token and 2.1 MB over RDRAM headroom; rank-128 head +11.8 ms/token); 2026-10-24_q16_head16k_prereg_review_v1.md.

Do, in order:
1. Evidence on vocabulary size versus quality at 50-200M parameters (scaling-law-with-vocabulary work, over-tokenization, byte-level and tokenizer-free models such as byte latent and MambaByte-style results, small-model vocabulary studies). Compute what a 16K head costs in parameters as a share of a ~90M model at d=512.
2. Evidence on whether a teacher-matched student tokenizer improves distillation transfer, versus cross-tokenizer methods that keep any tokenizer (ALM, universal logit distillation, DSKD, MinED, byte-level distillation, cross-tokenizer likelihood scoring at ICLR 2026). What transfer loss does boundary mismatch of 9-19% actually cause?
3. Alternatives: keep 8K and use sequence-level or hard-label distillation; teacher-parametric rebuild once a non-Qwen teacher wins (what breaks: Engram n-gram addresses, cached targets, checkpoints); byte-level student and its N64 cost; mixed vocabularies.
4. Recommend, with a decision table and the cheapest experiments (CPU first) that would flip the recommendation, and what must be frozen before any GPU run so a tokenizer change cannot invalidate paired comparisons.

Definition of done: tokenizer_assumptions_v1.md with a table "claim | source URL | scale | applies here? | confidence" and the decision table. Separate repo-measured numbers from cited ones.
Never touch: repositories (read-only), downloads, GPU, other hosts, private data.
