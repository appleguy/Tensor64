# What Pebble 10M/25M teach us, and how to move our custom model forward

t64-lead, 2026-12-01 (night, Pacific). Owner request relayed by intake (~9:30 PM PST):
1. more Vision analysis;
2. a path for our custom model, if Pebble 10M/25M are coherent;
3. lessons for our training;
4. more example outputs.

The example outputs (item 4) are in `2026-12-01_pebble_10m_25m_sample_gallery.md`, and the owner page shows all 92 outputs: https://claude.ai/artifact/NuuB7c1ujzHUAeWP7wqCWL

**Evidence classes:** HOST (measured on a host), ANALYTIC (arithmetic), PROJECTION (a guess). No PHYS claims are made here.

## 1. Vision analysis: what the owner asked for, and where we are

Sources, read this session on mac.local under `/Volumes/NVM/Vision/`:
- `OWNER_VISION.md`
- `tensor64/tensor64-project-definition-20261029.md`
- `tensor64/tensor64-vision-refresh-20261107.md`
- `chatgpt-paperclip/OWNER-CURRICULUM-INPUT.md`
- the heading map of `tensor64/tensor64-autonomous-development-vision-v1.md`

**What the owner asked for:**
- **Outcome:** "a coherent language model at 1 token per second or better that uses all of the machine resources available."
- **Product:** short (24–64 token), coherent, knowledgeable, charming answers to unfamiliar convention-visitor questions, in the voice of Ultra, the cheerful N64 herself. It is "not a general-purpose assistant, trivia playback or conversation memory."
- **Domain shares:** retro games and hardware 35 %, science and stable knowledge 25 %, English and narrative 20 %, grounded conversation 15 %, persona 5 %. These are hypotheses, to be kept until measured.
- **Owner rules for the curriculum:**
  - Persona from early education.
  - Truth first; personality changes the delivery, not the facts.
  - Teach stopping.
  - English-only output, with markdown and control tokens allowed.
  - No translation machinery or hidden compute on the console.
- **Target date:** Nov 30, 2026 (soft). It appears only in agent-drafted handoffs the owner pasted, never in the owner's own words.

**Where we are against that target (Dec 1):**

| Gate (vision refresh §3) | Custom model (run2 / G2-B) | Pebble-25M base |
|---|---|---|
| Trained model exists | run2 is complete: 3.01 B tokens, step 23,000, on Flux. Its final checkpoint was never load-verified. | Yes: published, Apache-2.0, 25 B tokens |
| Coherence | G2-A 7/20 (gate is 10/20). The J4 panel scored 0/160 coherent. | Fluent English (HOST, examples). Facts are often wrong. |
| G2-B recovery run | Never launched. The trainer refuses to run until stable-chat admission happens (`tokenizer-g2b-evidence.md` §5.2). | n/a |
| Exported to an N64 pack | No. The G3 export is blocked on the layout contract. | Yes: λ=0.01 GPTQ pack, 18.36 MB, KL 0.015 bits vs FP32 |
| Runs in the emulator, matching the host | No | Yes: visit ROMs, 36/36 and 38/38 tokens |
| Physical speed | Not measured | 0.84–1.29 s/token ANALYTIC/SIM. First physical run on the night of Dec 2. |
| Chat register | No admitted chat data | The published chat checkpoints are broken (double-shift bug). Our repair gives fluent chat at +1 top-1 0.69 (HOST). |

**Reading:** the November target was missed on the custom-model track. It is reachable on the Pebble track: every stage on Pebble's side exists except the physical run and persona/knowledge tuning.

## 2. Are Pebble 10M/25M coherent? (HOST)

Yes, for the language. No, for the facts.

**Base models** continue prose fluently, with:
- correct syntax;
- on-topic sentences for a sentence or two;
- drift after that.

**Repaired chat models** (our single-shift SFT fix on 31 M assistant tokens, 10 min on one 3090):
- answer in the right register;
- use markdown lists;
- often get facts wrong: 10M says France's capital is Germany (25M gets Paris), and 25M says 7 × 8 = 16;
- 10M drifts more than 25M.

**Held-out smol-smoltalk test set** (`2026-12-01_pebble25_chat_checkpoint_eval.md`):

| model | +1 CE | top-1 |
|---|---:|---:|
| 25M-Chat, repaired | 1.287 | 0.691 |
| 25M base | 1.570 | 0.636 |
| 10M-Chat, repaired | 1.534 | 0.648 |

**Grade:**
- Coherent: yes.
- Knowledgeable: no.
- Charming: not yet, because no persona data has been used.

That maps exactly onto the owner's three adjectives: the language skill is solved at this size, and the knowledge and persona are curriculum work.

## 3. What Pebble teaches us (lessons for our training)

| # | Pebble did | We did | Lesson |
|---|---|---|---|
| L1 | **2,048-token vocabulary** (both sizes). Embeddings are 1.2 M of 24.5 M params at 25M. | Weeks choosing between 8K, 12K and 16K. At 16K the tied embedding alone is 2.6 M+ params, more than a whole 1M model. | At this size a small vocabulary wins. Spend the parameters on the body, not the table. Re-open vocabulary size with 2K–4K candidates, and measure bits per UTF-8 byte (the owner's metric), not tokens per byte alone. |
| L2 | **25 B tokens, about 1,020 tokens/param** | run2: 3.0 B tokens on a model with a 524K × 256 Engram table and MoE. Tokens per *active* param is far lower. | Train small models far past Chinchilla. Compute is cheap at this size (25M × 25 B ≈ 50 GPU-h on one 4090, ANALYTIC). Data quality and quantity, not compute, are the constraint. |
| L3 | **Six-source educational mix:** FineWeb-Edu 30, DCLM 20, Cosmopedia-v2 15, FineMath 15, FinePhrase 12, NPset 8 | P2 corpus is DCLM-EDU only. Retro share 0.8 % vs a 35 % target; persona 0.001 % vs 5 %. | Mix sources, including synthetic textbook text (Cosmopedia). Retro, persona and science content has to be generated or curated on purpose. It will not appear in web crawls at the shares we want. |
| L4 | **Simple dense hybrid:** 8 layers, 3:1 Mamba2:attention, d 608. Exports cleanly. | MoE + Engram + 2 shared layers × 2 loops. Export (G3) blocked for weeks. | Prefer architectures our N64 pipeline already runs. Pebble's architecture now has a working N64 path: GPTQ pack, RSP v2 GEMV, matching the host in the emulator. A new architecture has to beat that at the same N64 cost on held-out BPB before it earns its export work. |
| L5 | **Chat via a short SFT**, ~250 M tokens of smol-smoltalk | Chat admission is still pending | A base model becomes a chat model with tens of millions of tokens in minutes (our 31 M-token repair). Chat is cheap once the base is good. Spend effort on the base and the curriculum, not the chat ceremony. |
| L6 | **Shipped a double-shift label bug** in both chat models. Their own card scores were near random. | We caught it with a +1/+2 target-offset test. | Make the offset test a training gate on every SFT run: +1 top-1 must beat +2 top-1 on held-out data. It costs seconds. |
| L7 | Facts are wrong at 25M even with 25 B tokens | Our goal needs "knowledgeable" | Don't expect facts to come from scale at this size. Teach a narrow, curated fact set (the curriculum's "40 concept families × 8 paraphrases"). Consider retrieval from cart storage (the SNES "fact book" idea, `2026-12-01_tiny_model_prior_art_486_snes.md`). |
| L8 | smol-smoltalk includes code, so 10 of 24 repaired-25M samples open with a code fence (gallery) | The owner wants English-only output | Filter SFT data to the student's expressive vocabulary (the owner's own idea, curriculum input §2.3). Decoder-side, suppress a leading code fence. |

## 4. Path forward for our custom model (recommendation)

**Recommended: make Pebble-25M base the trunk of Ultra, and train *our* model by continued pre-training and SFT on top of it.** Keep from-scratch training as the next experiment, with Pebble as the bar to beat.

Phase 1, next 1–2 days: "Ultra-on-Pebble" (HOST, then EMU, then PHYS).
1. **Curriculum SFT set**, sized to the owner's spec:
   - ~40 concept families × 8 drafted answers in the five topic shares;
   - an Ultra-voiced version paired with a neutral version of each answer;
   - answers of 24–64 tokens with EOS;
   - authored by a strong model and critiqued in a fresh context (owner rule).
   - Plus a filtered, code-free smol-smoltalk subset as general chat replay.
2. **Fine-tune** Pebble-25M base: single-shift loss on assistant tokens only, the offset-test gate (L6), and about 10–30 M tokens. Use the existing `pebble_chat_repair.py` recipe on one idle GPU, about 10–20 min.
3. **Evaluate:**
   - a blind A/B judge, as in JOB 3, against the repaired chat model on a frozen 24-question convention panel;
   - factuality and persona scored separately (owner rule);
   - held-out BPB.
4. **Export** through the existing GPTQ pack and visit-ROM path (pack size unchanged, so speed is unchanged). Verify in the emulator, then run on the console.

Phase 2, in parallel and cheap: "TN-Pebble from scratch" (HOST).
- A same-architecture 10M/25M model with a **2K vocabulary**, trained on Pebble's public six-source mix plus our retro/science/persona synthetic share.
- 10–25 B tokens, about 10–50 GPU-h (ANALYTIC).
- Its only question: can our own data mix beat Pebble-25M base on *our* held-out convention panel at the same size? If yes, that becomes the trunk. If no, we keep Pebble and spend effort on the curriculum.

Phase 3, decide the old track:
- Run the outstanding run2 final-checkpoint load and its held-out BPB on the same panel. This is cheap, and it closes the run2 question with a number.
- Park G2-B (MoE + Engram, 16K tokenizer) unless it beats Pebble-25M at the same N64 cost. Don't spend more on tokenizer ceremony at 16K.

**What stays the same:**
- the N64 runtime work: RSP GEMV v2, PI pipelining and the CP-SAT schedule;
- the Dec 2 console run.

All of it applies directly to a Pebble-architecture model we train.

## 5. What needs an owner decision

- The direction itself: Pebble-25M as the trunk (fine-tune) versus from scratch first. Asked via intake, with Pebble-trunk as the default.
- The GPU for Phase 1 and Phase 2: wrx80 GPU 2 (idle 3090, used for today's owner-approved repair) or Flux. Phase 2 needs about 1–2 days of one GPU.
- Publishing repaired or Ultra weights to HF stays gated on a fresh owner OK (unchanged).

## 6. Addendum (night of Dec 1): measured accuracy and coherence (HOST)

The owner asked how accurate and coherent the repaired 25M really is. Both repaired models are FP32 checkpoints run with FP32 inference.

**Quiz** (48 short questions: geography 12, science 12, math 8, language 4, history 4, retro 8; greedy decoding, repetition penalty 1.2, 48 tokens):

| model | regex hits | actually correct | answers that open a code fence |
|---|---:|---:|---:|
| 10M repaired | 4/48 | 0/48 | 12/48 |
| 25M repaired | 4/48 | about 1/48 (Paris) | 32/48 |

**Blind grading** (20 open prompts, 80 tokens; Haiku grader, blind to which model wrote which answer, scores 0–2):

| model | coherent | fluent (of 40) | on-topic (of 40) | correct (of 40) |
|---|---:|---:|---:|---:|
| 10M repaired | 1/20 | 17 | 21 | 3 |
| 25M repaired | 2/20 | 7 | 10 | 5 |

The 25M's low fluency score comes mostly from code-fence answers: 15 of its 20 open answers start with code.

**Correction to §2:** "coherent: yes" holds only for short base-model prose continuations. As a question-answering chat model, the repaired 25M is *not* coherent or accurate. This strengthens L7 and L8: the next step is the code-free SFT plus the curated Ultra curriculum, not more general chat data.

**Code-free SFT attempt:**
- Setup: smol-smoltalk filtered of code (92,764 train rows), 30 M tokens, wrx80 GPU 2.
- Ran 9:39–9:48 PM PST and reached step 3950/6103, loss about 1.4. Then WRX80 lost AC power and rebooted, and no checkpoint survived. Per ops-audit, the chassis reported "ac-failed" and the BMC lost power; the power log ends as a concurrent pip install stepped CPU draw from 147 to 186 W. The owner is checking the PSU/circuit.
- GPU 2 peaks during the run: 223 W, 1680 MHz, 3.1 GB.
- Rerun pending a fleet slot; the rerun will save every 1000 steps.
- Raw outputs are under the session scratchpad and `wrx80:~/T64-build/pebble_quiz_20261201.json`.

## 7. Addendum: can Pebble-25M grow into our recurrent / MoE / Engram shape? (answered to the owner, Dec 1 night)

Yes, it's realistic, as zero-init grafts onto the Pebble-25M trunk: each new module starts as a no-op, so the model begins exactly where Pebble is. Order:
1. **Engram** lookup table first.
2. **Upcycled MoE**, only in the 2 attention-block FFNs. The Mamba blocks have no MLP to expand.
3. **Retrofitted recurrence** (looped block) last, and only if the looped block stays resident in RDRAM.

**Kept fixed:** the 2K vocabulary and d 608. No tokenizer swap.

**Gate for each graft:** it must beat Pebble-25M + Ultra SFT on held-out BPB and on the convention panel, at the same N64 cost.

The owner chose Pebble-25M trunk + Ultra SFT (intake 20261201-213122-1b03); the from-scratch 2K-vocab run stays as the challenger.

## 8. Read before resuming custom-model training: recurrent weights (owner, 2026-12-04)

The owner asked that this be remembered:

> "I heard that for recurrent models to train, they need to first be done as dense models and then fade in the recurrent weights' influence."

Status: reported as something heard. Not checked against sources and not tested here. Check it, and consider a dense-first schedule that ramps the recurrent path in, before planning the retrofitted looped block (section 7, step 3) or any recurrent training run.
