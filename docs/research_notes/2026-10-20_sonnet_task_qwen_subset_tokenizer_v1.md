# Sonnet task: Qwen-subset 8K tokenizer measurement + Qwen3.8 tokenizer check (2026-10-20 01:1x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium. Mac CPU only: no GPU, no WRX80, no console; download only small
tokenizer/config files (no weights). Owner questions (01:0x 10-20, verbatim): "Can we choose our tokens to be an overlapping set or
is that not the best idea?" and "Shouldn't we use Qwen3.8 instead of 3.5? Some 3.8 models even have an engram-like memory."
Start from Stage 0 (`experiments/teacher_transfer_v1/`, receipt `docs/research_notes/2026-10-19_teacher_transfer_stage0_receipt_v1.md`:
our frozen 8K tokenizer, Qwen3.5 tokenizer sha fe000e3e..., 95.3% exact rows, `subset_exact_scorer.py`).

1. Build "pruned-Qwen" tokenizers whose every token is a Qwen3.5 token: encode a G1 train-split sample (same sample policy as
   Stage 0; exclude locked-eval docs) with the Qwen3.5 tokenizer, rank tokens by frequency, take the top V closed under BPE
   merge parents (all 256 byte tokens + every parent of a kept token), keep Qwen's merge list restricted to kept tokens in Qwen's
   order, same pre-tokenizer/normalizer as Qwen (note the NFC difference from ours). V = 8,192 (minus our special-token slots),
   12,288, 16,384. Also variant "ours-patched": our frozen 8K with its ~4.7% non-Qwen tokens replaced by the best-ranked Qwen
   tokens not yet present (closure applied), keeping the IDs of the 95.3% unchanged.
2. Measure on the G1 validation documents and on the fixed val windows (as bytes): UTF-8 bytes/token for ours (frozen 8K), ours-
   patched, pruned-Qwen 8K/12K/16K; % of tokens that are exact teacher tokens (100% by construction for the new ones); how often a
   pruned-Qwen segmentation equals Qwen's canonical segmentation of the same chunk; and with `subset_exact_scorer.py`-style
   accounting what changes for teacher scoring (no expanded/dropped tokens). Unit tests for closure and that every emitted token
   decodes to the original bytes.
3. Qwen3.8 check: fetch only `tokenizer.json`/`tokenizer_config.json`/`config.json` for the official Qwen3.8 repos that exist on
   Hugging Face (e.g. Qwen3.8-27B, Qwen3.8-Flash-Next; record exact repo ids found); report sizes/architecture fields, whether the
   tokenizer is byte-identical to Qwen3.5's (sha), and the n-gram/"engram" memory config fields of Flash-Next. No weights.
Report `docs/research_notes/2026-10-20_qwen_subset_tokenizer_v1.md`: tables, the bytes/token cost of full overlap vs ours (the
decision number), and caveats. Git: guard first; `git add` only your files; `git commit -m "..." -- <paths>`; never touch
`experiments/t64_quality/` dirty files; push to main.
