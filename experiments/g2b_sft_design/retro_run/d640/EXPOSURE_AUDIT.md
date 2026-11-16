# D640 training-mix exposure audit

Read-only CPU audit of the mix8k-v2 token memmaps used by the D640 run. Produced by
`exposure_audit.py` (scan) and rescored with the piecewise mix. Raw data: `exposure_report.json`.
Scan ran on WRX80 under `/srv/wNVM/AI_Agent_Runtime/t64-d640-exposure/`; the D640 run directory,
its process, GPUs and lease were not touched.

## Inputs and assumptions

- Token files: `t64-mix8k-v2/train_{fineweb,tinystories,instruct}.bin` (raw little-endian uint16).
- Document layout: BOS=0 before and EOS=1 after each document. The EOS=1 layout is confirmed
  by the data (`eos_then_bos` 34946/34947 on fineweb, and the same pattern on the other sources).
  The trainer comment says EOS=0; the build script asserts EOS=1 and the data agrees with it.
- Tokens per optimizer update: 32 × 256 × 16 = 131,072. Tokens seen at step s = s × 131,072,
  so step 42,500 = 5,570,560,000 and step 50,000 = 6,553,600,000.
- Mix: `pre_mix` before step 15,264 is `fineweb=0.07, tinystories=0.63, instruct=0.30`
  (from `mix_manifest.json`). The live mix after the swap is `fineweb=0.047, tinystories=0.653,
  instruct=0.30` (from `run_meta.json` args.mix, which matches the lane task).
- Exposure = tokens the sampler draws from a source ÷ unique tokens of that source.
  The sampler draws a source per row by share and a uniform random window start, so the windows
  are not document-aligned. "Epochs" here are token-based approximations, not document passes.
- Unique tokens = tokens after removing exact duplicate documents. Token counts include
  BOS/EOS in the manifest (2 per document); the tables below use body tokens (BOS/EOS excluded).

## Duplicate keys

- Exact: sha256 of the document's token stream (BOS stripped), first 8 bytes.
- Near: sha256 of the first 64 tokens, first 8 bytes.
- UTF-8 bytes per source: **not computed**. The tokenizer `d640/tokenizer_8k.json` was not found
  on the Mac or WRX80 (sha 27ac228a…). The column is null in the report. See the gap below.

## fineweb

| Metric | Value |
|---|---|
| Documents | 34,947 |
| Body tokens | 139,121,594 |
| Exact duplicate documents | 0 |
| Near duplicate documents (64-token prefix) | 28 |
| Unique tokens | 139,121,594 |
| Tokens seen at 42,500 | 307,832,029 |
| Exposure at 42,500 | 2.213 |
| Tokens seen at 50,000 | 354,034,909 |
| Exposure at 50,000 | 2.545 |

## tinystories

| Metric | Value |
|---|---|
| Documents | 8,842,759 |
| Body tokens | 11,705,982,843 |
| Exact duplicate documents | 0 |
| Near duplicate documents (64-token prefix) | 30,070 |
| Unique tokens | 11,705,982,843 |
| Tokens seen at 42,500 | 3,591,559,971 |
| Exposure at 42,500 | 0.307 |
| Tokens seen at 50,000 | 4,233,485,091 |
| Exposure at 50,000 | 0.362 |

## instruct

| Metric | Value |
|---|---|
| Documents | 788,952 |
| Body tokens | 959,352,814 |
| Exact duplicate documents | 0 |
| Near duplicate documents (64-token prefix) | 4,360 |
| Unique tokens | 959,352,814 |
| Tokens seen at 42,500 | 1,671,168,000 |
| Exposure at 42,500 | 1.742 |
| Tokens seen at 50,000 | 1,966,080,000 |
| Exposure at 50,000 | 2.049 |

Sum of tokens seen at 42,500 across the three sources: 5,570,560,000 (matches 42,500 × 131,072).

## Single-mix comparison and cap

The trainer's launch-time check (`experiments/t64_quality/train_t64cs_d640.py`, ~1376–1388)
uses one final mix for all steps. It is a planning estimate against `max_exposure` (default 3.0).
Compared with the piecewise value at 50,000:

| Source | Single live mix at 50,000 | Piecewise at 50,000 | Step where piecewise reaches 3.0 |
|---|---|---|---|
| fineweb | 2.214 | 2.545 | ~60,280 |
| tinystories | 0.366 | 0.362 | ~410,800 |
| instruct | 2.049 | 2.049 | ~73,200 |

The single-mix estimate understates fineweb by about 0.33 at 50,000 because the pre-swap share
(0.07) was higher. The piecewise cap crossing is a rough extrapolation from the live share.

## Does any source pass ~4 effective epochs?

No. At 50,000 the highest exposure is fineweb at 2.55, then instruct at 2.05, and tinystories at
0.36. None reaches 4 by 50,000 and none reaches the trainer's 3.0 cap by then. fineweb would cross
3.0 around step 60,000 if the live mix continued. Exact duplicates are zero everywhere. Near duplicates are
0.08% of fineweb documents (28), 0.34% of tinystories (30,070), and 0.55% of instruct (4,360). Repetition in D640 is therefore a token-count effect from the sampler, not repeated
documents. This argues against changing replay for D640 at 50,000. If a late quality phase is
added and runs past ~60k, it should cap fineweb's share so that it stays under 3.0 epochs. The
audit does not show a need for a replay change now.

## Gaps and open items

- UTF-8 bytes per source: not computed (tokenizer missing). Asked tensor64-lead in QUESTION.md.
- Trainer name discrepancy: the lane text names `train_t64cs.py`; the D640 run uses
  `train_t64cs_d640.py`. This audit cites the d640 trainer, and the sampler (LEFT=2, per-row source
  draw) comes from `train_t64cs.py`.
- Piecewise cap crossing (~60k) is an extrapolation at the live share, not a measured value.
