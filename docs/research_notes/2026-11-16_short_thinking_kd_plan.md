# Short-Thinking Distillation Plan for the Student (D640+8K & Post-Training)

**Date:** 2026-11-16  
**Beads:** `t-train.5`, `t-train.10`  
**Supersedes:** "Answers only, no thinking" proposal in [2026-11-14_model_quality_focus_plan.md](file:///Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-thinking-kd-plan/docs/research_notes/2026-11-14_model_quality_focus_plan.md) (§F, §L)  
**Owner decision (selector, 2026-11-15):** The student emits a short thinking span (~30 tokens) before each answer, distilled from the post-trained teacher (Nemotron, the justified KD teacher; thinking on for the span only).

---

## 1. Teacher Generation: Extracting ~30-Token Thinking Spans

To avoid both unbounded teacher reasoning and the privileged-information bug identified in the think-kd red-team (where logit KD on answers conditioned on a long teacher thought gives the student context it will never have at inference time), teacher generation uses a **two-phase generation** with Nemotron:

1. **Phase 1 — Short thinking span (`max_tokens=36`, thinking ON):**
   - Prompt Nemotron with thinking enabled (`<think>`).
   - Stop on `</think>` or at the `max_tokens=36` hard cap (targeting ~30 tokens; ~36 teacher tokens allows ~30 student 8K tokens plus closing punctuation).
   - **Truncation / closing rule:**
     - If `</think>` is emitted within `<= 36` tokens, keep the span and strip outer whitespace.
     - If the cap is hit without `</think>`, truncate back to the last complete sentence or clause boundary (`. `, `; `, `\n`) at `>= 12` tokens; if no boundary exists at `>= 12` tokens, fall back to a comma boundary at `>= 15` tokens, otherwise drop the item. Never keep mid-word fragments.
   - Record teacher token IDs and top-k logprobs (`top`) for the kept thinking tokens (and `</think>` if naturally emitted).

2. **Phase 2 — Answer conditioned on the kept span (`max_tokens=200`–`384`, thinking OFF / closed):**
   - Feed `<think>{kept_think}</think>\n` as the assistant prefix and generate the answer until `<|im_end|>`.
   - Because the answer is conditioned on the exact short span the student will emit, training and inference prefixes match.
   - Record teacher token IDs and top-k logprobs (`top`) for all answer tokens and `<|im_end|>`.

3. **Filtering (extending `experiments/g2b_sft_design/posttrain/build_records.py`):**
   - **Thinking span:** drop if empty, `< 5` student tokens, or `> 40` student tokens.
   - **Answer:** require `finish == 'eos'`, non-empty after markdown stripping (same `MARK` / plain-text cleaning as `build_records.py` / cleaned set), and no stray `<think>`/`</think>` tags.
   - **Context window (`SEQ = 256`):** the complete rendered window (`BOS + turns + EOS`) must fit `<= 256` student tokens (`templates.chat(..., max_tokens=256)` never truncates). At ~35 user tokens + ~30 think tokens + 7 control tokens, ~184 tokens remain for the answer.

---

## 2. SFT / KD Data Format and Span Delimiters

The G2-B control ABI in `experiments/g2b_sft_design/templates.py` and both frozen tokenizers (`p1_v1` 16K and `d640-8k-frozen` 8K, sha `27ac228a`) already define the thinking delimiters:

| ID | Token | Role |
|---|---|---|
| `0` | `<\|t64_bos\|>` | Sequence start |
| `1` | `<\|t64_eos\|>` | Final assistant turn end |
| `2` | `<\|t64_eot\|>` | Non-final turn end |
| `3` | `<\|t64_pad\|>` | Padding (`IGNORE = -100` in labels) |
| `5` | `<\|t64_user\|>` | User role marker |
| `6` | `<\|t64_assistant\|>` | Assistant role marker |
| `7` | `<\|t64_think_start\|>` | Start of short thinking span |
| `8` | `<\|t64_think_end\|>` | End of short thinking span |

### Rendered Token Layout

```text
[BOS, USER, ...user_toks..., EOT, ASSISTANT, THINK_START, ...think_toks..., THINK_END, ...answer_toks..., EOS]
```

- **Record schema (`records.jsonl`):** assistant turns with thinking carry `{"role": "assistant", "think": "...", "text": "..."}` (or `["assistant", {"think": "...", "text": "..."}]`); non-thinking supply records keep `["assistant", "..."]` unchanged.
- **`templates.chat()`:** when `think` is present on an assistant turn, emit `[ASSISTANT, THINK_START, *think_ids, THINK_END, *answer_ids, EOS if final else EOT]`. For multi-turn records, earlier turns omit `think` (or strip prior `THINK_START..THINK_END` spans) so the 256-token window holds conversation history.
- **Tokenizer parameterization:** `build_records.py` takes `--tokenizer` (`d640-8k-frozen/tokenizer.json` for D640+8K), mapping Nemotron top-k bytes to student first-token IDs.

---

## 3. Loss Positions: Soft KD vs. CE

`sft_open.py` applies `loss = (1 - w) * CE + w * KD` (default `w = 0.5`) where `CE` runs over all `y != IGNORE` positions and `KD` runs over aligned positions in `kd.jsonl.gz`:

| Sequence Position (Target `y`) | CE (`labels`) | Soft KD (`kd.jsonl.gz`) | Notes |
|---|---|---|---|
| `BOS`, `SYSTEM`, `USER`, user text, `EOT`, `ASSISTANT` | Masked (`-100`) | None | Prompt/role masking unchanged |
| `THINK_START` (`7`) | **CE** | None (CE-only) | Deterministic transition after `ASSISTANT` |
| `...think_toks...` | **CE** | **Soft KD** (aligned) | Byte-aligned Nemotron top-k -> student first-token |
| `THINK_END` (`8`) | **CE** | **Soft KD** if natural `</think>`, else CE-only | Truncated spans get CE-only on `THINK_END` |
| `...answer_toks...` | **CE** | **Soft KD** (aligned) | Same byte-span alignment & `--min-mass 0.5` filter |
| Final `EOS` (`1`) | **CE** | **Soft KD** | Teacher `<\|im_end\|>` maps to student `EOS` (`1`) |

- Unaligned positions (teacher token strictly shorter than student token, `< min_mass`, or markdown-stripped mismatch) and plain `chat1m_records.jsonl` supply records take **CE-only** automatically.

---

## 4. Adapted Short-Horizon Pilot (`t-train.5`)

Per the owner's direction, we want **one coherent model** (no extra control arms such as no-thinking vs. thinking or lambda sweeps). We retain the paired **CE vs. KD+CE** arms at seeds `1996` and `1997` **only** because `t-train.5` acceptance explicitly requires that paired comparison to decide the objective:

- **Base checkpoint:** D640+8K 1B review checkpoint (`ckpt_step_7632.pt`, once reviewed), replacing the obsolete `p1_v1` pretrain-only LFM2.5 cache.
- **Data:** Nemotron short-thinking + answer items (with `THINK_START`/`THINK_END` delimiters) + matched supply pairs, tokenized with `d640-8k-frozen/tokenizer.json`.
- **Arms (4 runs, `H = 190` updates, `batch = 32`, `micro = 16`, `lr = 1e-4`, QAT `q15` INT4 on):**
  1. `ce-1996`: `KD_WEIGHT=0` (SeqKD / CE on teacher text + delimiters), seed `1996`.
  2. `kd-1996`: `KD_WEIGHT=0.5` (CE + soft KD on thinking & answer spans), seed `1996`.
  3. `ce-1997`: `KD_WEIGHT=0`, seed `1997`.
  4. `kd-1997`: `KD_WEIGHT=0.5`, seed `1997`.
- **Primary readout & decision rule (`t-train.5`):** held-out `val_ce` (pair-grouped) plus held-out answer bits/byte (`fixed95`, `panel391`, `heldout200`, evaluated with the student's generated thinking span). **KD+CE ships** as the single post-train objective only if `KD - CE <= -0.02` nat/token (equivalent bits/byte scaled by `ln(2)`) at **both** seeds `1996` and `1997` and exceeds the CE seed-to-seed spread; otherwise **CE-only (SeqKD)** ships.

---

## 5. Cost Budget: N64 Latency, Data, and GPU

### N64 Latency (`D640 + 8K` at measured ~190 ms/token)

From `codesign/capacity_1000/D640_E10_RUN_PREP.md` Pass 9 (`190.6 ms/generated token`; nominal `~190 ms/token`):

- **Thinking span overhead (`30` think tokens + `2` delimiters = `32` tokens):** `32 * 190 ms = 6,080 ms` (**6.08 s**; `6.10 s` at `190.6 ms/tok`).
- **End-to-end ms/answer (thinking + answer + `EOS`):**

| Answer Length | Answer Only (no think) | With 30-tok Thinking (+2 delims) | Overhead |
|---|---|---|---|
| 20 tokens (+1 EOS) | 3,990 ms (3.99 s) | **10,070 ms (10.07 s)** | +6.08 s (2.52x) |
| 40 tokens (+1 EOS, 1–3 sentences) | 7,790 ms (7.79 s) | **13,870 ms (13.87 s)** | +6.08 s (1.78x) |
| 60 tokens (+1 EOS) | 11,590 ms (11.59 s) | **17,670 ms (17.67 s)** | +6.08 s (1.52x) |
| 94 tokens (+1 EOS, Nemotron median) | 18,050 ms (18.05 s) | **24,130 ms (24.13 s)** | +6.08 s (1.34x) |

By comparison, on the older D512+16K model (`778.2 ms/token`), 32 thinking tokens cost `24.9 s`; D640+8K makes short thinking ~4x cheaper (`~6.1 s`).

### Data & Teacher Generation Cost

- **Full post-train set (`23,072` prompts):** at `30 think + 94 answer = 124 tokens/prompt`, total is `~2.86M` tokens. On W680 3090 (IQ4_XS at ~192 tok/s), serial generation takes **~4.14 h**; batched on a RunPod 4090 or H100 it is under 1 h.
- **Pilot subset (`2,000`–`3,000` prompts for `H=190` at `batch=32`, 2 epochs):** `2,000 * 124 = 248k` tokens, **~21.5 min** at 192 tok/s.
- **Storage:** `kd.jsonl.gz` (top-24 sparse targets) adds ~30 positions per record (~30% larger than answer-only), remaining under 100 MB compressed for 23k records.

### GPU Cost (RunPod Secure 4090, ~$0.89/h)

- **`t-train.5` 4-arm pilot (`H=190` updates/arm):** ~10–15 min per arm on 1x 4090 (**<$1.00 total** for all 4 arms), using the `f8f8d4fd` `posttrain.sh` + `runpod_setup.sh` hand-off.
- **Full 1B post-training run (winning objective):** ~30–45 min on 1x 4090 (**~$0.50–$0.75**), followed by `review_checkpoint.sh` (`NO_COOLDOWN=1`) export and console-matched scoring.
