# Model coherence and accuracy: focus plan

2026-11-14 · Tensor64 lead (Opus seat) · owner request: shift the focus from speed to the model's coherence and accuracy.

## Where we stand

- **Shipped model:** G2-B seed 1996, checkpoint `81bf07a6`, architecture `e86cfa93`.
  - 932.1M parameters in total: 805.3M are Engram tables and 126.8M are the core plus experts.
  - It uses ten experts with top-1 routing, the p1 16K tokenizer, rank-128 head, INT4 QAT and a 256-token context.
  - It runs at 778.2 ms/token, which is 1.285 tok/s.
  - The console output is bit-exact with the C sampler on 2,048/2,048 records (b-ecz).
- **Training budget:** 3.0B main positions over 851.8M unique TRAIN tokens (about 3.5 epochs), then a 1,280-update SFT. The design targets 5M unique supervised assistant labels; the Q&A factory has produced about 38k so far.
- **No quality score exists for this ROM.** `docs/research_notes/2026-11-11_path_to_2toks/04_quality.md` §1 found no fresh, independently scored coherence or correctness panel bound to `81bf07a6`. The 2,048-record parity proves the console matches the trainer. It says nothing about whether the answers are good.
- **What we know about quality comes from older studies:**
  - **Sampler study (g2a):** no arm reached 10/20 coherent. Repetition penalty 1.3 reached 7/20 and greedy 0/20 (`docs/research_notes/g2a_sampler_decision.md`).
  - **Diagnosis:** forks were "provisionally chat-undertrained" (t-tok-correctness).
  - **Capacity:** MoE gave −0.025 NLL and 1.5× Engram rows gave −0.017 NLL, both measured on matched runs.
  - **Distillation:** it has not yet earned a quality credit. SCO-339 measured KD−CE = −0.00075 BPB with a CI crossing zero.
  - **Loops and EOS:** the fixed95 diagnostics are unresolved. Loop failures moved −0.66 pp, CI [−3.55, +1.97].
  - **KD teacher screen:** Qwen scored 1.72 and Nemotron 1.48, CI [−0.42, −0.06]. That rests on one judge and 128 prompts.

**Headroom:** the owner's operating target is 1–2 tok/s. At 1.0 tok/s, the gap between 1,000 ms and 778 ms leaves 222 ms. At the measured PI rate that is about 4.3 MB more streamed weights per token, +31% active bytes (raw-transfer bound, tool-computed). **Owner decision ({{d}}): spend it.** The next retrain may run as slow as 1.0 tok/s to buy a bigger model.

**Owner decisions ({{d}}):**
- The speed budget goes down to 1.0 tok/s for capacity.
- Speed and hardware lanes keep going in parallel.
- The owner blind-rates about 20 answers per round alongside the two model judges.

**First matched score (t-train.18, tok-sonnet, {{d}}):** on 20 clean prompts with a blind Sabi judge across 5 paired seeds, the Qwen-answer students scored 0.29/2 and the Nemotron-answer students 0.34/2. The difference is +0.05, CI [−0.08, +0.19], so the teachers can't be told apart. The absolute level is very low, which confirms that data and capacity matter more than teacher choice.

## Guiding rules (from our own evidence)

1. **Measure before optimizing.** Every change is scored on one sealed panel, with paired seeds and separate dimensions. That evidence comes from `experiments/teacher_transfer_v1/tiny_kd_research/SYNTHESIS.md` passes 2, 7 and 25, plus *Below the Noise Floor*. Seed SD can reach tens of points, and about 174 paired seeds would be needed to resolve 0.10 BPB at historical variance (KD-teacher review, Web 11-11).
2. **Score what the console runs.** Quality is scored on integer-runtime output, not on trainer floats. Teacher-forced top-1 agreement is 0.9966, but greedy positional agreement is only 0.953.
3. **Use the cheap loop first.** SFT and decay branches start from saved stable checkpoints. An SFT pass is planned at about 1.8 h on a 4090, so data and recipe changes can iterate daily. Full pre-training reruns are for combined wins only.
4. **No assumed credit.** KD, the tokenizer and INT3 earn credit only from a paired, preregistered result (path-to-2tok/s 05_plan).

## Technical areas

### A. Evaluation and measurement (the foundation; blocks everything else)

- **Evidence:**
  - t-train.18 has built the sealed holdout: evalq95, fixed95, panel391 and screen128, with instruct-overlap items excluded.
  - The G2-B rubric is frozen: 20 prompts, ≥10/20 coherent, κ≥0.60 (`experiments/g2b_evaluation_v1/`).
  - The blind packet protocol exists (358e9b10).
  - The current loop score measures only `max_4gram≥3` and stop=EOS; `mean_f1=0` is a placeholder (tiny-KD synthesis).
- **Gaps:**
  - No correctness answer key on most of the panel.
  - Only one judge (Sabi).
  - No multi-turn or long-session test, although long sessions are an owner requirement (`USER_REQUIREMENTS.md` item 5).
  - No persona or style score bound to the current ROM.
  - Lineage gaps (b-tox.3).
- **Do:**
  1. Build one quality scorecard with separate dimensions, not a composite:
     - coherence;
     - factual correctness, against a verified key;
     - relevance;
     - persona and staying in the 2002 frame;
     - length and format;
     - EOS and loops.
  2. Use two independent local judges, Sabi (W680) and DeepSeek (WRX80), plus a small blind human sample. Report κ per dimension.
  3. Add a 10-conversation multi-turn panel (5–8 turns each) that tests memory of earlier turns within 256 tokens.
  4. Report paired seed-cluster CIs. Preregister thresholds per dimension before unblinding.
  5. Score the shipped `81bf07a6` first, from console-identical integer output, as the baseline row.
- **Beads:** t-train.18 (P0), t-train.10.6, b-tox.3, b-vi34 (evaluation half).
- **Lane:** tok-sonnet owns it. Judges run on local models.

### B. Failure diagnosis on the current checkpoint (CPU, no GPU)

- **Evidence:**
  - The steer-train Web memo (11-10) §B lays out a three-step test:
    1. verify the template and control IDs;
    2. log the raw greedy IDs with their top-5 logits;
    3. teacher-force the approved answer.
  - It separates three causes: a chat-undertrained model, a template or decoder bug, and a sampler problem.
  - Known harness bug: `prompt_clipped` checks only the initial prompt, so it can miss sliding-window eviction during a 96-token answer.
- **Do:** run the three steps on `81bf07a6` with TRAIN and DEV items, and fix the clip logging. The result decides whether the next lever is data (D), sampler (K) or a bug.
- **Lane:** a Sonnet medium lane, one session.

### C. Pre-training corpus (general knowledge and fluency)

- **Evidence:**
  - 851.8M unique admitted tokens are reused about 3.5 times, against a 4-epoch cap. Repetition hurts generalization non-monotonically (tiny-KD pass 3, controlled contamination study).
  - Owner direction: retro-era sources (Nintendo Power scans, kept private), Encarta-style general knowledge, nostalgia content.
  - The Data Lead goals include a G1 rebuild and a score-2 test.
- **Do:**
  - Grow clean unique tokens before growing epochs.
  - Rebalance toward the demo audience: retro gaming and tech, 1990s–2002 general knowledge, simple English.
  - Run document-level quality filtering with rejection receipts, near-dedupe, and 13-gram/MinHash decontamination against every eval set.
- **Beads:** b-vi34 (P0), Data Lead G-A..G-G.
- **Lanes:** a Luna medium research lane for sources. Mechanical filtering goes to the local pools.

### D. Chat, SFT and persona data (likely the largest single lever)

- **Evidence:**
  - Labels are at about 0.8% of the 5M target; `81bf07a6` was trained with far less chat data than designed.
  - Filter-v3 kept 2,691 records (t-train.10.5).
  - The factory is moving Sabi from author to reviewer, with DeepSeek Maya-S beside GLM (t-qa.1).
  - Owner requirements:
    - short answers (1–3 sentences);
    - a female Ultra persona;
    - stay inside the 2002 frame;
    - no refusals or AI boilerplate.
- **Do:**
  1. Scale the factory to the first 250k-label shard, then 1M.
  2. Ground answers in TRAIN sources so correctness can be checked.
  3. Add multi-turn conversations, not only single Q&A.
  4. Keep assistant-only masked loss and an explicit EOS contract.
  5. Run SFT-only branches from the stable checkpoint at each shard size (paired seeds) to measure the data-scaling curve.
- **Beads:** t-qa (P0), t-qa.1, b-vi34.
- **Lanes:** the NAR factory on local models. Reviews use local models.

### E. Training recipe and schedule

- **Evidence:**
  - WSD with late INT4 QAT is the current recipe.
  - The decay mix is 22.5% chat and the SFT is 1,280 updates.
  - Checkpoints are chosen by the frozen DEV composite.
  - WSD helped in older matched runs.
- **Do:**
  - Sweep the decay-phase chat fraction, SFT length and learning rate on the cheap branch loop, scoring each with A.
  - Add an SFT data-ordering curriculum (persona last).
  - Change one variable per pair.
- **Lane:** tok-sonnet on GPU0.

### F. Distillation (KD)

- **Evidence:**
  - Teacher-answer sequence KD (SeqKD) is the cheapest arm that works with text alone (tiny-KD synthesis decision table).
  - Logit KD needs byte-aligned matching across the two tokenizers: ALM (approximate likelihood matching) or BPM (byte-prefix marginalization) (tok-decision-aid, 11-10).
  - Scoring only 10–20% of assistant and EOS positions costs about a fifth of full scoring (think-kd strategy, 11-09).
  - Logit KD on positions with the full teacher thought in context feeds the student privileged information it will never have (think-kd red-team).
  - Earlier pilots: the LFM Base teacher gave −0.137 and −0.093 nat/token over 190 updates, but the owner rules out a Base teacher. SCO-339 found no significant gain.
  - Teacher throughput is still serial at about 481–1,650 tok/s (b-rd6e).
- **Do:**
  1. SeqKD first: the provisional Qwen teacher writes thinking-off answers to the factory questions, and the student trains on the text.
  2. Settle the teacher with the second judge plus matched CE (t-train.5).
  3. Only then run the selective logit-KD pilot with ALM (t-train.5, t-train.5.2, b-rd6e).
  4. On-policy KD (GKD) is a later arm.
- **Beads:** t-train.5, t-train.5.2, b-rd6e, b-tox, t-train.10.6.
- **Lanes:** a Sonnet medium lane for the batched scorer. The pilot runs on GPU0.

### G. Tokenizer

- **Evidence:**
  - The p1 16K tokenizer is the incumbent. The 12K tokenizer costs +0.0236 BPB, with paired CI [0.0205, 0.0266] over two seeds (steer-train §A).
  - Per-teacher tokenizers gain only 0.8–1.4%.
  - E3 v2 is a paired P16/C16 design with leakage fixes (Web review 11-11, 4323a4e0).
  - The owner wants no early freeze, plus English-normalized input.
- **Do:**
  - Finish E3 v2 as a single paired comparison, then decide by the steer-train rule: BPB plus a correctness veto.
  - Keep tokenizer work from crowding out data and SFT. Its effect is small next to the chat-data gap.
- **Beads:** t-train.8, t-train.8.8.
- **Lane:** tok-sonnet, after the matched-CE run.

### H. Architecture and capacity ("fill the tiers")

- **Evidence:**
  - Capacity results so far: MoE −0.025 NLL (one seed); Engram 1.5× rows −0.017 NLL (replicated); a third loop gave no gain (650M screen).
  - Head rank r128 has never been measured against higher ranks.
  - Owner direction: no parameter cap. The core goes in RDRAM, the experts in SC64 SDRAM and Engram on the SD card. Freed RDRAM goes to a bigger core.
  - Candidate experiments are listed in path-to-2tok/s 04_quality §3: more experts at fixed active width, head rank, Engram growth, and a core-width × table 2×2.
- **Do:**
  1. Head-rank evaluation on the real checkpoint (already built, CPU).
  2. Engram row growth at a fixed lookup count.
  3. More experts at fixed active width.
  4. The owner released the headroom down to 1.0 tok/s. Size a wider shared or expert FFN and core with Tick to fit about 1,000 ms/token, then design it with Web Extra High.
- **Lanes:** Web Extra High for the architecture design. Tick sizing by hw-sonnet. Training on GPU0, with GPU2 when free.

### I. Context and long conversations

- **Evidence:**
  - The context is 256 tokens with a resident hot KV cache.
  - The serial replay is verified to position 255 and refuses position 256 cleanly (fc7ccd00).
  - Long demo sessions are an owner requirement.
- **Do:**
  - Measure multi-turn failure on panel A3.
  - Cost a 384/512 context in Tick against freed RDRAM.
  - Consider host-side turn trimming. The host side is the visitor adapter; the model is unchanged.
- **Lane:** hw-sonnet for the Tick costing.

### J. Quantization and numerics

- **Evidence:**
  - INT4 QAT, measured as above.
  - INT3 (b-r5ha) is a speed lever that risks quality.
  - Numerics design memo (Web, 11-10): the integer contract is versioned and immutable.
- **Do:**
  - Under the quality focus, demote INT3.
  - Run a per-tensor sensitivity audit, then test INT8 for the head, router or attention if A shows a gap and the bytes fit.
  - Measure the trainer-to-integer gap on the quality panel.
- **Beads:** b-r5ha (demote to P3).

### K. Decoding and sampler

- **Evidence:**
  - The live sampler is `t75-q6-rep13-full-history-v1`.
  - In g2a, repetition control raised coherence from 0/20 to 7/20 and cut severe repetition from 20/20 to 0/20.
  - A dedicated `sampler_selection_panel.jsonl` exists, separate from the gate panel.
- **Do:**
  - Re-tune temperature, top-k and repetition window on the selection panel for each new checkpoint.
  - Keep C-sampler bit-exactness.
  - It costs nothing on the console and is the fastest quality lever.
- **Lane:** tok-sonnet, CPU.

### L. Thinking tokens

- **Evidence:** the think-kd red-team recommends answer-first with thinking off. At about 1 tok/s, 30 reasoning tokens add about 30 s per answer.
- **Do:** keep thinking off; the teacher may think offline. Defer t-train.12 (P3).

### M. On-device confirmation

- Every candidate ROM gets the 2,048-record parity check, plus the A panel generated on the console and scored blind.
- The quality claim is made on console output.
- **Lane:** hw-sonnet with the SC64 lock.

### N. Compute and lanes

- **GPU0:** the main training and SFT queue (tok-sonnet). **GPU2:** owner jobs first, then second seeds.
- **Judges and factory:** W680 Sabi and the WRX80 DeepSeek slots.
- **Web Extra High:** a design review of this plan, then the architecture design in H.
- **No new Terra sessions.** Sonnet medium lanes do the builds.

## Phased order

| Phase | Work | GPU | Exit |
|---|---|---|---|
| 0 | A scorecard + two judges + multi-turn panel; B diagnosis; baseline row for `81bf07a6`; K sampler re-tune | none | baseline scores with CIs; failure cause named |
| 1 | D chat-data scaling via SFT-only branches; E recipe sweep; F SeqKD arm | GPU0, short runs | data-scaling curve; best SFT recipe |
| 2 | F teacher decision + selective logit-KD pilot; G E3 v2 tokenizer decision; H head rank, Engram rows | GPU0 + GPU2 | each lever kept or dropped by its preregistered rule |
| 3 | Combined retrain: larger clean corpus (C), chosen tokenizer, capacity per the headroom decision, best SFT; console ROM | GPU0 + GPU2, multi-day | new ROM beats `81bf07a6` on the scorecard, bit-exact on console |

Speed work continues only where it frees bytes for capacity (H) or keeps the console path exact.

## Update {{dt}}: root cause found (b-913l.2, fd676915)

- **Cause:** the shipped `81bf07a6` never got SFT. The stage was skipped because the chat supply was empty.
- **Decay chat:** 0.046% realized (198,912 targets) against 22.5% designed. That is exactly the four-use cap on 49,728 unique labels: the mixer worked as designed, and supply was the limit.
- **Symptoms:** 0/32 greedy answers stop and 32/32 loop. EOS NLL is about 8 nats, against a uniform 9.7.
- **Conclusion:** the model is effectively a base model, so area D (chat supply) is the first lever.
- **Next:**
  - first real SFT pilot on all existing chat (GPU0, tok-sonnet);
  - bulk chat supply to at least 1M labels (b-913l.6, lane t64-chat-supply).
