# Open ONLY after candidates.md is saved
t64-codesign's own shortlist so far (anchored on the repo and the owner's mention; expect it to be incomplete or wrong):
- Gemma 4: E2B, E4B, 12B, 26B-A4B (MoE, 3.8B active), 31B dense; one shared tokenizer (sha256 prefix 12bac982b793c44b); HF repo created 2026-03-12 (31B), Apache 2.0.
- Qwen3.8-Flash-Next (125B-A6B + 20M-entry n-gram memory; HF created 2026-08-24; license "other" = Qwen Community License 1.0), Qwen3.8-27B dense (2026-08-05, Apache 2.0), Qwen3.8-2.4T-A95B. Only post-trained repos were listed for Qwen3.8 by HF API search.
- Qwen3.5 family (older tokenizer-identical sibling; release date unverified).
- Seen only in secondary blogs, UNVERIFIED: Kolibri-1 (78B/3.46B active, Apache 2.0, Oct 2026), Nemotron 3.5 Bolt 74B-A9B-24GB (OpenMDW license, Oct 2026), Mistral Small 4 119B-A6B (Mar 2026; Apache vs NVIDIA license conflict), Muse Glimmer 30B (Meta), GLM-5.3 753B, Kimi K3 2.8T, OLMo 3 (Nov 2025, likely too old).
Measured by us (CPU, 1,920 excerpts): boundary coverage of our current 8K student tokenizer = 81.6% vs Qwen3.8 and 80.6% vs Gemma 4, so tokenizer fit alone does not separate them.
