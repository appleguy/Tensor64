# Candidate card: Liquid LFM2.5-24B-A2B (2026-10-27, written by t64-lead)

Why this exists: the owner asked (10-27, after selecting Lightning Base) to assess this model's tokenizer fit and other properties, and to compare a few other candidates. Lightning Base stays the working teacher; this is a comparison, not a switch. Labels: FACT = read from Hugging Face on 10-27; HOST = computed here on Mac CPU from the public tokenizer files, no training text; ANALYTIC = arithmetic or generic estimate, not measured; TO MEASURE = needs t64-training.

## What the linked repo is (FACT)
- `unsloth/LFM2.5-24B-A2B` (rev f8919e5dc304fd3c82b194963dc16a1a59f88623) is Unsloth's re-upload of the POST-TRAINED reasoning model (always thinks first, tool-calling), not the base. The matching base is `LiquidAI/LFM2.5-24B-A2B-Base` (rev 9156f24f4a227a259b09011f4e0295aa8f57db01, ungated). Our teacher tests use bases only, so any comparison must use the Base; its tokenizer.json is 9 bytes different in size from the linked one (probably special-token details; TO MEASURE: confirm the vocabulary is identical).
- 23,971,585,280 parameters, BF16 (47.9 GB of weights in 10 shards), 2B active per token. Architecture `Lfm2MoeForCausalLM`: 40 layers, 30 short-convolution layers and 10 full-attention layers (32 heads, 8 KV heads), hidden 2048, 64 experts with 4 active per token, 2 dense layers, tied embeddings, 131,072-token context, 36T training tokens.
- Languages: English plus 15 others. License "LFM 1.0": free for research and for commercial use below US$10M annual revenue, not licensed above it; derivative works must carry the license and notices; terminates on breach. Needs a plain owner read before any distillation use (not legal advice).

## Tokenizer (HOST, public files only)
- Byte-level BPE, 124,893 vocabulary entries plus 124 added tokens (120 special), 293,320 merges, no byte fallback, same byte mapping as ours. Lightning: 131,072 entries (999 excluded as added), 269,443 merges. Ours: 16,384 entries, a Lightning subset.
- Exact-string overlap: 15,329 of our 16,384 entries (93.6 percent) exist in the LFM vocabulary; 77,038 entries are shared between Lightning and LFM (58.8 percent of Lightning's, 61.7 percent of LFM's). So an LFM-matched 16K would need a rebuild from the LFM vocabulary (about 1,055 of our current entries are absent) and a fresh alignment measurement; our existing Lightning-based work does not transfer for free.
- Pre-tokenizer differs: LFM splits digits in groups of up to three (`\p{N}{1,3}`, Llama-3 style, with English contraction rules); Lightning and our 16K split digits one at a time and split letter runs on case boundaries. That matters for arithmetic and for aligning a 16K student with the teacher.

## Fit on a 24 GB card (ANALYTIC, generic bits per weight, not measured)
23.97B parameters: about 19.7 GB at 6.6 bits, 17 GB at 5.7 bits, 14.7 GB at 4.9 bits, plus KV and activations. The usable limit is 23,040 MiB with 1.5 GiB spare. Compared with Lightning (30B, Q4_K_M peaked 23.9 GB, too big), this model could run at higher quality on one 4090 and leaves room for two copies at 4-bit. Not verified: llama.cpp support for this architecture and the pinned build.

## TO MEASURE (t64-training, Mac CPU only for the tokenizer part; no GPU, no WRX)
1. Same Stage A panel as the Lightning stage 1: bytes per token and aligned-row share for the LFM tokenizer and for a best-effort LFM-subset 16K; share of LFM token mass outside that subset; digit-handling effect.
2. Teacher quality (bits per byte on the panel versus Lightning) only after the Lightning quant frontier lands, and only on the Base. Not part of this row.
3. Fill the same card for each further candidate the owner names.

## Measured tokenizer fit (HOST / ANALYTIC)

`HOST`: Mac CPU, nice 10, three tokenizer threads; public tokenizer files only, no model weights or GPU. The existing Stage A proposal panel has 64 documents and 372,587 UTF-8 bytes. Full-panel and currently-unflagged metrics are identical because the supplied HMAC sidecar identifies zero Stage A flag IDs. That sidecar covers Q16 train/selection only, and the panel remains proposal-only; this is not leakage clearance or staging authorization. Alignment is the pooled share of student ordinary-token end-byte boundaries also present in the named full-tokenizer teacher.

| Student tokenizer | Bytes/non-special token | Aligned boundaries vs LFM full | vs Lightning full | Own-teacher token occurrences retained |
|---|---:|---:|---:|---:|
| Full LFM Base | 4.44795 | 100.00% | 97.36% | 100.00% |
| Existing Lightning 16K | 3.74245 | — | 85.45% | 86.87% |
| LFM Global-mass 16K | 3.99411 | 89.66% | 88.30% | 91.61% |
| LFM Merge-closed 16K | 3.85605 | 86.41% | 85.16% | 87.83% |

`HOST`: the LFM 16K vocabularies were ranked only on eligible Q16 train after the 297 current M1/M3 HMAC exclusions; Stage A was not used for selection. On that train mix, the Global-mass / Merge-closed candidates retain 93.44% / 89.73% of LFM token occurrences. The current Lightning 16K retains 86.87% of Lightning occurrences on the Stage A panel. These are tokenizer occurrence shares, not softmax probability mass. All 64 documents round-trip for each tokenizer. The Base and linked tokenizer files have identical model vocab (124,893 entries), merges (293,320) and added tokens (124), but their pre-tokenizers differ; use the Base tokenizer for this candidate. The nine-digit synthetic probe is pre-tokenized by LFM in 3/3/3 digit groups and by Lightning as nine one-digit groups. A 16K subset can omit LFM triples and split them into smaller pieces, changing both sequence length and alignment for numbers.

`ANALYTIC`: on this panel, the LFM Global-mass 16K has 6.72% more bytes per token than Lightning 16K (6.30% fewer tokens for the same bytes), while its boundary alignment to the full Lightning teacher is 2.85 percentage points higher; Merge-closed has 3.03% more bytes per token (2.94% fewer tokens) and aligns 0.29 points lower. Thus an LFM-matched 16K looks modestly cheaper in sequence length, with comparable-to-better boundary alignment depending on the selection rule; these tokenizer measurements do not establish model quality or distillation loss. Keep Lightning Base as the working teacher. Before any LFM distillation, the owner must review LFM 1.0; the 178 legacy General-root train hits and four validation hits remain unmapped, so the leakage hold stays OPEN and the teacher comparison stays UNCLEAN.

Receipt: `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/lfm25_24b_a2b_candidate/run_01/final_receipt_v2.json`, SHA-256 `50bc46e3788247f821943bc57d4884de14b795e2a034feaa979f1ba41543522c`. This uses the corrected v2 Lightning-reference occurrence coverage; the earlier supplemental v1 field counted student IDs as teacher IDs. No teacher score or training was run.
