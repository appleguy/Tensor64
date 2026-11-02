# Frozen research plan: LFM24 family against Ultra16K

**Owner-authorized tokenizer-only experiment, 2026-11-02, HOST/UNCLEAN, no model inference, student training or GPU.** Prepare only metadata/tokenizer assets from official public repositories at pinned revisions. Source text remains in private original locations on the Mac Pro and is not uploaded. No model weights are downloaded.

## Candidate tokenizer identities to verify

- `LFM2.5-8B-A1B posttrained`: already pinned local original `tokenizer.json` SHA256 `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`.
- `LFM2.5-24B-A2B posttrained`: official `LiquidAI/LFM2.5-24B-A2B`, pinned source revision `1769516...` if resolved; published full tokenizer hash `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`; if byte-identical to 8B, avoid redundant structural training. Verify exact repo commit on download.
- `LFM2.5-24B-A2B Base`: official `LiquidAI/LFM2.5-24B-A2B-Base` revision `9156f24f4a227a259b09011f4e0295aa8f57db01`; published `tokenizer.json` SHA256 `c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689`. Different from posttrained. Benchmark difference before proposing it as teacher.
- `LFM2-24B-A2B` older non-reasoning model: public `LiquidAI/LFM2-24B-A2B`, pinned exact observed repository revision `14a1452eefd62aa7f11e479513873a30462a5fd3`. Original tokenizer identity not yet measured; source hash learned only after official download and verified against repository metadata. No claims about equivalence beforehand.
- Ultra frozen student: SHA `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`, EOS0/PAD1. Do not modify original tokenizer, teacher specials or trained weights.

All downloaded bytes must be placed in new versioned PRIVATE folder, SHA256 checked before parsing. Zero paid inference or weight downloads.

## Same-source diagnostics, predeclared

- Keep the exact existing 713 ASCII-excerpt source (`d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00`) to compare with earlier teacher-family stats; this is train-role held-aside, not an independent lockbox.
- Also test **1,670 source-group-blocked web-domain examples** and **2,500 Wikipedia-family examples** from `lineage_ascii_v2` private panels; the manifest SHA is `b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831`.
- Use actual native BPE encode/decode with pinned ByteLevel bytes. Score only exact same-input lossless examples for all candidates; disclose any case where an original tokenizer emits source special/control IDs or fails exact reconstruction, and report missing/excluded source denominators. No conditional logging of raw text or private row IDs.
- Per teacher: existing Ultra student boundary coverage C_s; native teacher endpoint retention C_t; actual teacher-token occurrence O_t; teacher tokens per Ultra token; mean bytes/teacher token; independent teacher vocab string overlap; per-model native EOS and normalization / pretokenizer metadata.
- Document-weighted 5000 paired resamples per panel, seed 20261102, 95% bootstrap for *new* teacher-vs-old-LFM C_s delta on common input; do not mistake C_s for probability mass. Track two distinct diagnostic families and legacy 713 separately. If candidate original tokenizer is not supported by the installed HF tokenizers parser, stop with exact blocker, not invented data.
- Use a **single canonical non-English-ban** only for newly proposed student 16K; original teacher tokenizers must retain all source characters and IDs. No new student tokenizer is trained here.

## Gate and interpretation

An original model-family tokenizer identical to 8B reduces adapter engineering cost, **not proof that the larger teacher is better or fits one RTX4090**. Advancing 24B to a logit teacher requires measured single-GPU+CPU-offload memory and 6 GiB post-load VRAM reserve, native EOS handling, BF16/Q8 fidelity, comparable source-authorized answer and label quality. Source rights and semantic-disjointness remain UNCLEAN. No output can overwrite existing source, no C1 training, no lockbox.

Deliver deterministic source code and aggregate receipt with hashes to existing SCO-413 / SCO-396, not a duplicate Paperclip issue. Private tokenizer assets retention through at least 2026-11-30; exact tokenizer files remain on private volume, do not commit them or any private source text.
