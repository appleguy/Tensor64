# Tiny 2.1: design, cost ledger, capability and failure modes (gc-2czn.1)

Seat `tensor64-lead`, 2026-11-26. Bead `gc-2czn.1`, epic `gc-2czn`.
Every number here is either read from the release or computed from its exact shapes; the
capability numbers are the held-out run recorded on `gc-2czn.2` (seat `claude-rc`). Nothing here is
an N64 measurement — the N64 sizing built on this study is `2026-11-26_n64_upsized_design.md`.

## 0. Sources

| item | value |
|---|---|
| repository | `github.com/WollyMonjac/Tiny-2.1`, MIT (`LICENSE`) |
| snapshot | `/Volumes/NVM/AI_Agent_Runtime/research/gc-2czn-tiny21/Tiny-2.1-repo-snapshot/` @ `4934844` (repo README + `training/` + `dos/`) |
| working clone | `/Volumes/NVM/AI_Agent_Runtime/tmp/tiny21/Tiny-2.1/` (same files; used for the run) |
| `training/tiny2.pt` | sha256 `16a3b456c5eff78513c586cfd9225755e1af8573afbb411203c9a6dfda36a58d` |
| `dos/TINY.BIN` | sha256 `4b603237070ad9084433537bf8d6c7470d0fc583e6a4f1f03c00cd17264e7095`, 381,808 B |
| `dos/TINY.C` | sha256 `18c95b9e716928dd1055a21e3bafab965cab0b43211d006420a7f78d1078599e`, 41,204 B |
| README | sha256 `db184c5ad92a4d02fb27c33bb116f7b864d367b9b4c810fad0f8391b5bfeeed9` |
| data licences | `DATA_LICENSES.md`: three fact files carry ODbL / CC BY-SA; rest MIT |
| press | Tom's Hardware, Mark Tyson, 2026-11-22 (owner-supplied PDF, sha256 `35671d47b5407ca37bbfc5266022f8461e9a3dfd40257cb26365c53aef69d6a6`) |

## 1. Architecture (exact, from `training/train2.py`)

A plain pre-norm decoder-only transformer, letter in / letter out.

| item | value |
|---|---|
| vocab | 97: id 0 = BOS/stop, id 1 = newline, ids 2..96 = printable ASCII 32..126 (`encode`/`decode`) |
| context | 128 positions, **learned** absolute embedding |
| width / depth / heads | D = 96, L = 4, H = 4 (head dim 24), HID = 256 |
| block | pre-norm → q,k,v,o (no bias) → residual → pre-norm → fc1 → **ReLU** → fc2 → residual |
| norm | RMS-style `x * rsqrt(mean(x²)+1e-5) * g`, g learned, no bias |
| output | final norm → logits = x · `emb.weightᵀ` (head **tied** to the input embedding) |
| attention | `F.scaled_dot_product_attention(..., is_causal=True)`, no dropout, no RoPE/ALiBi |
| init | emb/pos N(0, 0.05); linears N(0, 0.5/√fan_in) |
| params (checkpoint) | **366,528** |

## 2. Parameter ledger (exact)

| term | shape | params | share |
|---|---|---:|---:|
| embedding (tied head) | 97 × 96 | 9,312 | 2.5 % |
| position | 128 × 96 | 12,288 | 3.4 % |
| q, k, v, o per layer | 4 × 96 × 96 | 36,864 | 10.1 % |
| fc1 | 96 × 256 | 24,576 | 6.7 % |
| fc2 | 256 × 96 | 24,576 | 6.7 % |
| norms per layer | 2 × 96 gains | 192 | 0.05 % |
| **per layer** | | **86,208** | 23.5 % |
| 4 layers | | 344,832 | 94.1 % |
| final norm | 96 | 96 | 0.03 % |
| **total** | | **366,528** | 100 % |

Layers are 94 % of the model. The embedding is small only because the vocabulary is 97 letters:
a 2,048-token BPE at the same width would cost 196,608 params (54 % of today's whole model).

## 3. Compute per token (MACs = multiply-accumulates, forward only)

| term | MAC/token | note |
|---|---:|---|
| qkv | 27,648 | 3 · 96² |
| o | 9,216 | 96² |
| mlp f1 + f2 | 49,152 | 2 · 96 · 256 |
| **per layer** | **86,016** | |
| 4 layers | 344,064 | |
| tied head | 9,312 | one 97 × 96 GEMV |
| attention QK + AV | 192 · t | grows with position t; 24,576 at t = 128 |
| norm/softmax/exp | ~1–2 k | not MACs; float ops |

Forward total: **359,520 MAC at t = 32**, **371,808 at t = 96**, **377,952 at t = 128**.
Training adds ~3× for backward (≈ 4× forward per token). The model is 0.35–0.38 MMAC/token; by
comparison Pebble-25M is ~25M MAC/token (≈ 66×).

## 4. Training recipe (`train2.py`)

| item | value |
|---|---|
| objective | next-letter cross-entropy, **answer span only** (`mask = 0` over question + newline, `1` over answer + newline) |
| batching | 64 sequences, length-bucketed (48 examples × 32 samples per pool) so padding is small |
| optimizer | AdamW, lr peak 2e-3, betas (0.9, 0.98), wd 0.01 on 2-D params only |
| schedule | 200-step warmup, cosine to 3 % of peak, or constant-then-linear-decay (`decay_frac`) for resume/polish |
| clipping | grad norm 1.0 |
| epochs | time-based (`train MINUTES OUT.pt`), not a fixed token count |
| resume/grow | `--from TINY.BIN --resume tiny2.pt` grows width/HID/layers while preserving the old function (new outputs zero-initialised) |
| seed | torch 0; batch sampler seeded from wall clock |
| hardware | normal CPU; `torch.set_num_threads(2)` |

The "grow" path is notable: width/depth can be added without a loss jump, which is how a 367K
checkpoint could be scaled up for N64 rather than retrained from scratch (quality of that path is
untested here).

## 5. Data format

- `training/facts/` — 3,817 lines across 23 files (`animals.tsv`, `elements.tsv`, `geo*.tsv`,
  `lang.tsv`, `words2.tsv`, `history.txt`, `body.txt`, `dos.txt`, `food.txt`, `world.txt`, …).
- `gen2.py` turns each fact into question/answer pairs in many wordings; `TRAINING.TXT` documents
  the input format.
- Sequence = `question + "\n" + answer + "\n"`, truncated to 128 **characters**; loss masked to the
  answer. One fact therefore supplies many distinct sequences (wordings), and the model never sees
  a question it must answer without the answer text present.
- At inference `answer_many` feeds `question + "\n"` and samples greedily until a byte ≤ 1 (BOS or
  newline), capped at 128 positions.

## 6. Quantized artifact and DOS runtime

`export()` writes `TNY2` + 4 × int16 header (D, L, H, HID), then per table: one **fp32 scale per
row**, then the row as int8 (`absmax/127`, symmetric). Norm gains are fp32. Total **381,808 B**
(97·100 + 128·100 + 4·89,728 + 384 + 12), which matches the released file exactly.

The DOS program (`TINY.C`) is faithful to that format but is **not** an integer kernel:

- `matvec` is scalar float accumulate over `w[c] * x[c]`, scale applied per output row;
- K and V are re-quantized **to int8 per position** (`store()` returns a scale per 96-vector),
  so the KV cache is 96 B per layer per position plus a float scale;
- norms are float `rsqrt`; softmax uses `exp` with a −60 clamp;
- README: needs ~540 KB free conventional memory, runs on 486DX/Pentium with an FPU, "an answer
  takes a few seconds"; without an FPU it emulates and takes minutes.

Consequence for any N64 port: the DOS loop cannot be copied. The VR4300 has an FPU but scalar float
throughput is poor, and the measured N64 reference is an **int8 × int8 → int32** scalar GEMV at
4.3 MMAC/s on a router-sized row (`2026-10-19` ROM 2), with two independent physical results at
1.72 MMAC/s (per-element, 672-wide) and 2.2 MMAC/s (INT4 under RSP traffic) for small rows. The N64
kernel would dequantize per row exactly as `matvec` does, but in integer arithmetic, and its rate
should be assumed nearer 1.7–2.2 MMAC/s until a same-shape GEMV is measured.

## 7. Measured capability (`gc-2czn.2`, seat `claude-rc`)

Run on the released `tiny2.pt` — i.e. the int8-quantised copy the DOS binary also runs — via a
PyTorch venv, held-out per kind:

| band | accuracy |
|---|---:|
| facts | 28 % |
| tables | 76 % |
| landlocked | 46 % |
| borders | 26 % |
| reverse (letter/word) | 70 % |
| reverse2 | 90 % |
| yes/no | 68 % |
| combo | 58 % |
| numbers | 71 % / 65 % |
| letters | 80 % |
| unknown-animal refusal | 86 % |

Direct probes: exact trained questions 4/4; paraphrases 2/4; out-of-corpus 0/5 sensible (N64 → "It
is 24.", transformer → "It is in North Macedonia.", 17×23 → 96, poem → "A small doe."). The README
itself states it makes things up confidently outside its ~3,500 facts. Verdict of record: a
template-bound letter generator, not a general language model.

## 8. Why byte-level + facts QA works at all

1. **Closed world.** The answer distribution is a table lookup learned from repeated wordings; the
   question is a near-unique key, so the model mostly needs key → value association, not reasoning.
2. **Answer-only loss.** Every gradient step is spent on the answer letters; the question text is
   free context. A 367K model can memorise ~3.5K short answers because each answer is ~4–12 bytes
   and the mapper is shallow.
3. **97-way output.** Each step chooses among 97 letters, so even a weak hidden state gives high
   per-letter accuracy; an 8-letter answer needs only 8 argmaxes.
4. **Causal char model is compositional enough** for a few formats (reverse, letter counting) —
   those are exactly the bands that score 70–90 %.
5. **Tied embedding** halves the parameter cost and ties input/output letter geometry, which helps
   a tiny model.

## 9. Failure modes (mechanism, not just symptom)

| failure | mechanism | evidence |
|---|---|---|
| confident nonsense out of corpus | closed-world memorisation; no fallback token or abstain objective | 0/5 out-of-corpus probes |
| paraphrase brittleness | byte-level keys differ in spelling; the model has no token-level synonym structure | 2/4 paraphrases |
| fact bands at 26–46 % | multi-hop/association facts (borders, landlocked) need more capacity or retrieval, not more wordings | held-out bands |
| context waste | 128 **bytes** ≈ 20 English words; a question + long answer fills it | `encode`/CTX |
| long answers truncate | decode cap 128 positions; stop at newline only | `answer_many` |
| Q/A confusion | answer-only mask means the model never learns to produce questions | `batch()` mask |
| no composition | 4 layers × 96 wide, 344K layer params; arithmetic 17×23 → 96 | probe |
| KV precision | K/V stored as int8 per position in DOS; fine at this size, untested for longer context | `store()` |
| template leakage | `gen2.py` wordings are finite; held-out "facts" are still template-shaped | eval design |

## 10. Which dimensions scale best

Marginal parameter cost at the released shape (exact):

| dimension | Δparams | note |
|---|---:|---|
| width +1 (D 96→97) | **6,882** | 4 layers × (12D + 2·HID) + V + ctx + 1; also raises MAC/token quadratically |
| MLP width +1 (HID) | 768 | linear in L; cheap capacity |
| depth +1 layer | 86,208 | 23.5 % of the model per layer |
| vocab +1 | 96 | embeddings dominate at BPE sizes (2,048 → +196,608) |
| context +1 | 96 | position table; attention cost grows with t, KV grows with L·D·t |

Ranking for what a *tiny* model actually lacks:

1. **Tokenizer / data breadth first.** Byte-level wastes 128 positions on ~20 words and makes
   paraphrase keys brittle. Moving to a 1–2K BPE (Pebble uses 2,048) buys ~3–4× effective context
   and word-level generalisation for 0.2–0.4M embedding params. This is the single biggest
   capability-per-byte lever and the one `gc-2czn.2` names first.
2. **Training data and objectives second.** 3,817 facts × templates is a lookup table. Adding
   narrative/general text plus a small instruction mix changes what the model *can* be asked.
   Capacity without data just memorises more templates.
3. **Width (D) third.** It is the cheapest way to add true capacity per MAC after the tokenizer is
   fixed (6.9K params per unit), but MAC/token grows ~quadratically (ΔMAC ≈ L(8D + 2·HID)).
4. **Depth fourth.** 86K params and 86K MAC per added layer — good for composition, expensive at
   this scale; Tiny's own "grow" path exists but is unvalidated for quality.
5. **Context last.** 128 is already enough for QA; raising it multiplies KV and attention cost for
   little gain until the tokenizer is fixed.
6. **Vocabulary size** is a pure cost knob at fixed bytes/token: budget it against D, not free.

Projected effect of each step is *analysis*, not measurement: e.g. 96 → 192 width at L = 4 raises
params 366K → 755K and MAC/token 378K → ~0.9M, which at the measured 4.3 MMAC/s N64 CPU rate is
~0.2 s/token (0.5 s at the 1.72 MMAC/s small-row rate) instead of ~0.09 s. The concrete N64
geometries are in `gc-2czn.3`.

## 11. What carries to N64 and what does not

- Carries: byte-level or small-BPE decoder shape, tied head, pre-norm + ReLU block, per-row int8
  weight format, answer-masked QA training, grow-from-checkpoint path.
- Does not carry: the scalar **float** matvec (N64 needs an integer kernel), the 97-letter vocab
  (costs 4× context), and the DOS memory model (540 KB conventional; N64 has 4/8 MB RDRAM).
- Sizing, budgets and the run plan: `docs/research_notes/2026-11-26_n64_upsized_design.md`
  (`gc-2czn.3`).

## 12. Not claimed

- No N64/console number in this document. The 4.3 MMAC/s figure is quoted from the N64 CPU-GEMV
  measurement as the rate an integer port would be priced at; no Tiny port exists.
- No quality claim for any upsized geometry; the only measured Tiny quality is §7.
- The 486/Pentium "few seconds" is the README's statement, not a measurement we took.
