# Frozen experiment: active teacher-family specialized ASCII16K tokenizers

**Experiment ID:** active-teacher-ascii16k-v3, 2026-11-02, Mac Pro local CPU, source-pinned private research only. Integrates with SCO-396 and the new `teacher_registry_v1`. The exact teacher list is Nemotron 3.5 Lightning, Qwen3.6/Groot shared ordinary-BPE family, and Ling-3.0-tiny. **Qwen3.8 and LFM2.5 are NOT active**. Qwen3.6 and Groot are one tokenization family; model weights/quality still differ.

## Original student and source constraints

- Existing frozen Ultra16K: SHA256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`; 16,384 IDs, EOS0, PAD1. Unmodified.
- Each newly trained tokenizer must have 16,384 IDs: EOS0, PAD1, 256 ByteLevel base symbols and exactly **16,126 original corpus-trained ASCII raw-byte merges**, no international learned pieces, no source teacher control IDs, dependency-closed BPE merges, and source input/Unicode fixture byte-lossless encode/decode. Teacher-native NFC normalizer is deliberately excluded from *new student* tokenizers to avoid altering decomposed Unicode; original teacher tokenizer remains unchanged. The new student therefore is not literally the teacher tokenizer and does not qualify for original-BPE ordered-prefix exact scoring.
- Source pinned panel: `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/lineage_ascii_v2/PANEL_MANIFEST_V2.json` SHA256 `b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831`. DESIGN = 22,830 ASCII excerpts; diagnostics Web 1,670 and Wikipedia 2,500 (source-group blocked, **not** semantically sealed); extra legacy train-role 713 excerpts SHA `d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00`. Sources have rights flag `private_research_only_release_unreviewed`, so **no student model-training permission**.
- Original teacher tokenizer JSON source pins: Nemotron `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7`, Qwen3.6/Groot `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`, Ling `40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60`. Native teacher weight files and native source tokenizers unchanged. No Qwen3.8.
- Existing same-panel larger research controls: BalanceBPE and LFMPreTokBPE, output source `large_bpe_eval_v2_run02_lead_patch1/LARGE_SOURCE_FAMILY_COMPARISON_V2.json` (retain as an archived control; LFM is parked). Evaluate frozen Ultra directly on unchanged same diagnostic bytes rather than copying denominators.

## Candidates trained only on DESIGN split, before any evaluation

A. `NemotronPreTokBPE`: new ASCII16K HF BPE with Nemotron's original pretokenizer, no normalizer; **does not** borrow source teacher weights.
B. `QwenGrootPreTokBPE`: same but original Qwen3.6/Groot pretokenizer with native NFC removed from the **new student** only. Qwen3.6 and Groot share one original BPE and need one student geometry.
C. `LingPreTokBPE`: original Ling pretokenizer with NFC removed from **new student** only. This is the independently different tokenizer family.
D. Frozen Ultra16K control, never retrained or changed.
E. Archived `BalancedBPE` and `LFMPreTokBPE` as observational benchmarks from original prior SHA-pinned output, not additional active teachers.

## Predeclared metrics and gate

- Exact full student/teacher byte reconstructions; special tokens and all 256 base symbols correct; 16,126 learned merged tokens require all raw bytes below 0x80. Negative test against learned high-byte insertion.
- On **identical** web-family and Wikipedia-family diagnostics plus legacy 713, measure student bytes/token compression, student byte-end coverage `C_s` per each of 3 original teacher families, teacher endpoint retention `C_t`, exact teacher token occurrences in newly trained candidate ordinary pieces `O_t` (native occurrence, **not probability mass**), and ordinary vocab overlap. Count all exclusions and report byte-denominator changes.
- For each diagnostic family × candidate × teacher: 2,000 seeded paired bootstrap samples (`seed=20261102`), CI on `C_s` delta vs frozen Ultra. Never claim independent lockbox/publisher-level semantic cleanliness or predicted student-quality improvement.
- **Multi-teacher eligibility gate** on both source-group diagnostics: compression relative to Ultra >=1.0 (at least as many bytes/token) AND `C_s` delta >=-1.0 pp for **every** Nemotron, Qwen/Groot, Ling teacher. **Single-teacher eligibility** on both diagnostics: candidate own-family `C_s` >= frozen Ultra and compression >= Ultra. A research gate pass only authorizes follow-up, not student training or new head.
- Pareto rank (no one scalar winner) must note: geometry vs compression, original output-head width/residual/equivalence, CPU tokenizer throughput, and future N64 token ROM/hardware. Frozen Ultra can win if no candidate clears gates.

## Execution, integration and safety

Use Mac Pro existing private corpus venv (HF tokenizers/NumPy); no model/teacher weights, CUDA, standing model lease, paid inference or offloaded model. Output private candidate tokenizer JSON and aggregate-only report under a **new create-only** private dir. Code/README/aggregate metrics only may be committed to the Tensor64 repo. Never commit raw excerpts, IDs, names of private sources, or per-example tokenization. Keep all artifacts until at least 2026-11-30. If CPU training or structural validation fails, record exact blocker, do not silently weaken ASCII/EOS constraints.

Separately, a future **full teacher native logits** adapter benchmark (BPM, exact BPE general-case recursion, span-aware GOLD, SeDi/E-SCOT baselines) must be source-pinned and model-admitted. GPU1 RTX4090 is optional only if a genuinely useful full-resident source teacher scorer passes the current no-offload, sole-GPU CAS lease, host reservations, model quality, driver/SC64/PAUSE/thermal/VRAM and model policy checks. **This tokenizer-only CPU experiment does not justify a GPU load.**
