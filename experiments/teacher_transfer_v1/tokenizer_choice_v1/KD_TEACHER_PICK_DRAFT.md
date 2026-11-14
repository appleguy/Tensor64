# KD teacher pick and per-teacher tokenizer table (DRAFT, b-tox / t-train.8)

Status: draft written 2026-11-12 while the e3v2 held-out evals and the DeepSeek-reference rescoring run. No teacher is
picked yet: the owner rule (b-tox, 2026-11-12) is to pick only from the family-neutral arms below. Numbers marked
OLD come from the 391-answer panel whose reference author is unresolved (family-biased); do not decide on them.

## Pick (2026-11-12)

KD teacher = Qwen (post-trained, thinking off); student tokenizer P16. Justification in the evidence table below and in tensor64-lead por.md. PROVISIONAL (D01: the Qwen lead over Nemotron/Mellum is a BPB ranking, not a demonstrated quality win; quality equivalence UNRESOLVED until the 512+ panel). Provisional on Ling, Nemotron, Mellum2, Gemma4, Granite and Xing: their DS/human arms need the Windows llama.cpp path (WRX is on Linux).

## Evidence so far

| Teacher | OLD ref BPB (391, T=1) | DeepSeek-ref BPB | Human-ref BPB (E0 v2 dev) | Temp-fit BPB | Notes |
|---|---|---|---|---|---|
| Qwen3.8 (AWQ, thinking off) | 0.849 | 0.747 (T=1, in-sample) | 1.100 (T=1, report fold) | DS 0.738, human 1.081 (T*=1.1) | best scored; vLLM top-64 + flat tail, 11-12 |
| Ling-3.0-tiny | 0.855 | pending | pending | pending | strong new candidate |
| Nemotron | 0.867 | pending | pending | pending | |
| Mellum2 | 0.927 | pending | pending | pending | Q8_0 GGUF only; vLLM cannot load it |
| Granite 4.1 | 1.166 | pending | pending | pending | |
| Gemma4 | 1.428 | pending | pending | pending | confidently-wrong, not a template fault (top-1 match 35.5%, NLL/token 5.14); temp rescore is the fair check |
| Xing4.0 | n/a | pending | pending | pending | job 322 failed, needs llama.cpp b12174 |
| LFM2.5 | n/a | 1.022 (T=1) | 1.867 (T=1) | DS 0.958 (T*=1.25), human 1.727 (T*=1.30) | final-answer SeqKD only. Think arms (vLLM, 385 of 391 rows closed): (a) answer after own thinking 1.544 BPB, (b) think+answer 3.087 bits/answer byte; thinking worsens answer fit |

Inputs on disk: DeepSeek refs `Tensor64-Private/working/b-tox-dsref/dsref391.jsonl` (391 rows, author, effort 100, seed
1996 per row); human arm `humanref_dev860.jsonl`; temperature fit `kd_engine_v1/temp_rescore.py`.

## Pick rule (predeclared)

1. Rank by report-fold BPB at the fit-fold temperature T*, on DeepSeek refs and on human refs; a teacher must be in the
   top three on both arms. Disagreement between arms is reported, not averaged away.
2. Hard gates: factual non-regression and EOT/stop behaviour (teacher must end answers), and a tokenizer route
   (below) that gives exact or cheap KD.
3. Ties (only when equivalence is demonstrated: paired CI wholly inside a preset band, ±5 pp or a declared nats/byte; a failed superiority test is UNRESOLVED, not a tie): lower teacher cost per position (b-rd6e batched scorer, ~3,000 tok/s measured on a shared 4090 with top-32).

## Per-teacher student tokenizer (from the 11-10 Web design review; the 11-11 kd-teacher-selection review wins on overlap)

| Teacher | First tokenizer to test | Why / constraint |
|---|---|---|
| Nemotron | P16 | existing frozen P16 route |
| Gemma4 | P16 | |
| Qwen | P16 | measured on 1,251 panel answers: 98.4% of Qwen token boundaries are P16 boundaries (span-sum alignment near exact), P16 +8.5% tokens; C16 not needed. Picked KD teacher |
| Ling | C16 | |
| Mellum2 | C16 | E2b: one fp32-logZ score cache (64-128 positions) replayed against P16, I12, C16 |
| LFM2.5 | P16 | final-answer SeqKD only; no faked no-think soft labels |
| Xing4.0, Granite | P16 (default) | no distinct-tokenizer evidence; follow the P16 decision, revisit only if either beats Qwen at T* on both arms |

Candidates: P16, I12, C16, T16/T8/T4, S16 (S16 gated on b-7bk.10). Rank experiments to run, not winners; re-rank on one
predeclared measurement: two-seed paired held-out answer BPB at matched FLOPs, factual and EOT non-regression as a hard
gate, console ms per completed answer as tiebreak. Status of the e3v2 P16 vs C16 held-out numbers: landed (RESULT.md); lead leans P16 (gap 0.06% vs C16's 8% more tokens); the P16/C16 result is UNRESOLVED/provisional, not a demonstrated tie, and P16 stays the operating default. Ling, Nemotron, Mellum, Gemma4, Granite and Xing still unscored on the DS/human arms (no HF weights; llama.cpp path).

## GGUF / vLLM arms (2026-11-12, report-fold BPB at fit-fold T*; answer-only, same DS-391 and human-860 text)

| Teacher (engine) | DS T* | DS BPB@T* | Human T* | Human BPB@T* |
|---|---|---|---|---|
| Qwen3.8-27B (GGUF Q4_K_M) | 1.10 | 0.7246 | 1.10 | 1.0483 |
| Qwen3.8 (vLLM AWQ) | 1.10 | 0.7380 | 1.10 | 1.0806 |
| Nemotron-3.5-Lightning (GGUF IQ4_NL) | 1.20 | 0.7496 | 1.15 | 1.0266 |
| LFM2.5-8B (GGUF Q8) | 1.20 | 0.8827 | 1.25 | 1.5476 |
| LFM2.5-8B (vLLM BF16) | 1.25 | 0.9576 | 1.30 | 1.7269 |
| Granite-4.1-3B (GGUF Q4_K_M) | 1.35 | 0.9387 | 1.45 | 1.5066 |
| Gemma4-26B-A4B (GGUF Q4_K_M) | 1.50 | 1.0376 | 1.50 | 1.4871 |

Reading: Qwen and Nemotron are the top two on both arms and split them (Qwen ahead by 0.025 on DS, Nemotron ahead by 0.022 on human); no CI yet, so under D01 the two are UNRESOLVED, not tied. Granite, Gemma4 and LFM are clearly behind on both arms. Qwen's GGUF and AWQ numbers agree within about 2%, so the engine gap is small for Qwen (larger for LFM, cause open). Ling, Mellum2 and Xing remain unscored. Pick stays Qwen as the provisional teacher (already trained against, best on the harder-to-fit DS arm), and Nemotron is the live alternative; the BPB ranking is a proxy, and the CE-vs-KD seed test (b-tox) decides whether any teacher beats CE.

## Qwen vs Nemotron justification skeleton (2026-11-14, b-tox; results slot in when the GPU2 arms land)

Arms (sqqwen vs sqnemo, same recipe, seeds 11-14 paired, plus 19; answers filtered identically): each must supply, per arm and seed:
1. Loop rate (max_4gram>=3, greedy, 400 prompts; script t64-seeds/loopci.py), EOS rate; evalq (95 unseen) reported separately from trainq (305).
2. Fixed95 teacher-forced nats/token and bits/byte, neutral and ultra references (fixed95_ce.py, seeds/f95-<arm><seed>/); references are model-written, not human gold.
3. Blind descriptive packet (protocol 358e9b10, `blind_packet.py --arms sqqwen,sqnemo --seeds 11-14`): responsiveness, coherence, repetition, two independent readers.
4. Panel F1/EOS/loops (seed_equiv.py) as a secondary, flagged as favouring the reviewed-answer family by construction.

Decision rule (predeclared): per metric, paired cluster bootstrap over prompts (CE/BPB: over the 95 items), band +-5pp for loop/EOS, +-0.03 BPB-equivalent for CE (set before reading results). A teacher wins only if it is better on loop/EOS AND not worse on fixed95 CE AND not worse in blind ratings, each with its CI outside the band; all metrics inside the band = TIE (keep Qwen, the provisional pick; no default change); mixed signs = UNRESOLVED with the cheapest discriminating run named. Tokenizer: teacher choice does not change the vocab (12K/16K per-teacher fits differ <0.1%); candidates stay open, nothing frozen: P16 16K, qwen-mix/nemo-mix 12K and 16K (bytes/token 4.60-4.80 Qwen text, 4.69-4.93 Nemotron text; decode table 122-167 KB; control ids 0..8 identical to P16; byte-level so zero unknown tokens).

Scope note (2026-11-14, lead-approved): the sqqwen/sqnemo arms ran on the 3090 (about 4x slower than a 4090), so every pair is scored on the same 95 evalq (unseen) prompts only; the 305 trainq prompts are dropped for these arms. sqqwen19 ran the full 400 and its evalq subset is used. Loop = max_4gram>=3 greedy; bootstrap over the 95 prompts. Runner: runloop3b.sh (loop95-<arm><seed>), fixed95 CE per arm/seed in f95-<arm><seed>.
