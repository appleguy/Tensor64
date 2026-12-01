# Pebble-25M decoder: blind judge, greedy vs greedy + repetition penalty (unblinded)

t64-lead, 2026-12-01. **Evidence class: HOST** for generation (real λ=0.01 GPTQ pack, the guest's own
C core built natively) and **UNVALIDATED** for the judge (local model rater, no owner labels).
Companion to `2026-12-01_pebble25_sampling_decoder.md`, which introduced the penalty.

## Question

The owner's frozen question, verbatim: *"Which one is plausible, clear text that stays on topic?"*
One pair per prompt, answer A, B or =.

## Arms

| arm | decoder | settings |
|---|---|---|
| **greedy** | argmax | `PEBBLE_SAMPLING=0` |
| **rep** | argmax + CTRL-style repetition penalty | `PEBBLE_SAMPLING=1`, `PEBBLE_TEMP_Q8=0`, `PEBBLE_TOP_K=40`, `PEBBLE_REP_Q8=333` (1.30), window 64, seed `0x54363434` |

`PEBBLE_TEMP_Q8=0` makes the rep arm deterministic too: the only difference between the arms is the
penalty. Both arms: 64-token cap, stop on EOS (id 0), same pack
`9589ebb2357b173a80d7ce72d8308aad3c7c40788f17f6917b5645148722d509`, same reconstructed
byte-level BPE tokenizer (verified byte-for-byte against the committed demo assets:
`prompts.bin d59336de…`, `vocab.bin b9d2f59e…`).

Fixture: `experiments/t64_quality/heldout_ontopic_v1.jsonl`, 72 prompts, 18 each of
story / explainer / howto / description, SHA-256 `e21e140d…`. All 72 sheet prompts match the
fixture exactly.

## Generation

Both arms were regenerated from the same host C core so the blind sheet could be unblinded by exact
string match. `main.c` caps a run at 16 prompts, so each arm is 5 runs (16/16/16/16/8).

| arm | prompts | tokens | hit 64-token cap | EOS before cap | shortest |
|---|---:|---:|---:|---:|---:|
| greedy | 72 | 4,608 | 72 | 0 | 64 |
| rep | 72 | 4,448 | 66 | 6 | 14 |

The rep arm's 160-token saving is entirely EOS: 6/72 continuations ended on their own (14–54 tokens).
Greedy never emitted EOS inside 64 tokens.

## Judge

`experiments/t64_quality/judge_blind_pairs.py`, the protocol's local rater: **ds4 at max effort**,
temperature 0, two fresh-context calls per item (A/B, then B/A with texts and stop/count metadata
swapped), swapped votes mapped back. 144 calls, 0 errors, 125,791 completion tokens of which 125,509
were reasoning tokens. It read only `sheet.md`, never the key.

Stability, per the protocol (only identical mapped preferences or identical ties count):

| | items |
|---|---:|
| stable A | 34 |
| stable B | 21 |
| stable tie | 1 |
| **unstable (abstain)** | **16** |

The 16 unstable items are 13 genuine order disagreements (including one-order ties) plus 3 empty
responses. That is a 22.2 % abstention rate, above the protocol's 1/16 calibration allowance; it is
the main reason to treat the tally as a screen, not a measurement.

## Unblinding

The sheet's texts drop newlines (the ROM `vocab.bin` has no newline token), so plain text compare
fails. Matching was done on token ids instead: each sheet text was decoded from its `PEBBLE_TOKEN`
ids with a pure-Python byte-level BPE decoder, validated 72/72 round-trip against `assets72/assets.json`,
then matched to the regenerated arm outputs by exact string.

**All 72 items matched exactly, zero mismatches.** Recovered key: sheet A = greedy on 38 items,
sheet A = rep on 34. (`key_recovered.json` kept with the run artifacts.)

## Result

| group | greedy | rep | tie | unstable | w/(w+l) | sign p (two-sided) |
|---|---:|---:|---:|---:|---:|---:|
| **all** | **27** | **28** | 1 | 16 | 0.509 | **1.0000** |
| story | 5 | 7 | 0 | 6 | 0.583 | 0.7744 |
| explainer | 8 | 5 | 1 | 4 | 0.615 (greedy) | 0.5811 |
| howto | 7 | 6 | 0 | 5 | 0.538 | 1.0000 |
| description | 7 | 10 | 0 | 1 | 0.588 | 0.6291 |

One-sided superiority for the rep arm: **p = 0.5000** (28 of 55 non-tied). 95 % Clopper–Pearson
interval on 28/55 ≈ 0.37–0.64. No stratum favours either arm at p ≤ 0.05; the largest split
(description, 10–7) is 17 items and not close.

**Verdict: a wash.** The judge cannot separate greedy from greedy + repetition penalty on 64-token
continuations. This is *inconclusive*, not evidence of equality: 55 non-tied pairs give ~50 % power
against a 60/40 true split, and the protocol asks for 69 non-tied pairs for 80 % power at 65/35.

## Caveats

- **Uncalibrated judge.** No owner labels exist for this sheet, so every number here is UNVALIDATED
  by the protocol's own rule. Its p-values may be quoted only after the 16-item owner calibration
  (≥13/16 exact agreement, zero opposite decisive reversals, ≤1/16 unstable). The 22 % abstention
  rate suggests this judge would struggle with that last gate.
- **Same model family as the lane.** The judge is ds4, the model that wrote this note; a shared blind
  spot is possible.
- **64-token continuations.** The protocol's panel is 300 tokens. At 64 tokens the judge mostly sees
  whether the opening is continued on topic, not whether the text stays coherent for a paragraph —
  which is exactly where the greedy loop pathology lives.
- **EOS is not a quality signal** by the protocol's instruction, and the rep arm's 6 early stops were
  not rewarded as such.

## Decoder recommendation

1. **Keep the repetition penalty as the chat decoder default** (`PEBBLE_SAMPLING=1`, rep 1.30/64).
   It is quality-neutral under this judge and removes the greedy loop failure mode documented in the
   sampling note (repeated-trigram share 0.343 → 0.000 on the demo prompts). Do **not** claim a
   quality win from this sheet.
2. **Keep `PEBBLE_SAMPLING=0` for the deterministic visit ROMs** — the owner's pick, and nothing here
   argues against it.
3. **Before quoting any judge p-value**, run the 16-item owner calibration. If it fails, this sheet is
   triage only and a promotion decision needs owner votes or a stronger served judge.

## Reproduction

```sh
# host core, per arm (5 chunks of <=16 prompts), 64-token cap
./host_greedy64 pack.t64p chunkN/prompts.bin chunkN/vocab.bin   # PEBBLE_SAMPLING=0
./host_rep64    pack.t64p chunkN/prompts.bin chunkN/vocab.bin   # PEBBLE_SAMPLING=1 TEMP_Q8=0 REP_Q8=333
python3 experiments/t64_quality/judge_blind_pairs.py notes/eval-greedy-vs-greedyrep --model ds4 --effort max
python3 experiments/t64_quality/blind_pairs.py score notes/eval-greedy-vs-greedyrep --candidate rep --require-complete
```

Inputs frozen at `notes/eval-greedy-vs-greedyrep/`: `sheet.md 1b0e1d4d…`,
`judge_ratings.txt af6b25a2…`, `judge_raw.jsonl cee7f093…`.
