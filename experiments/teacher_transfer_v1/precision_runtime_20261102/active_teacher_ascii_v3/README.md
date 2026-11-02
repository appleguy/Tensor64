# Executed active-teacher ASCII16K pretokenizer experiment (Nov 2, 2026)

**Evidence:** Mac Pro CPU / HOST / UNCLEAN / private-research-only; tokenizer design experiments, not model training. Original source code frozen *before* run: Tensor64 commit `3730ecaf`. Source panels and teacher tokenizers are SHA-pinned and unmodified. No GPU/model inference used.

## Inputs, rigor and source roles

Exactly **22,830 strictly ASCII design** documents trained three independent untrained new 16,384-ID HF ByteLevel BPE tokenizers. Evaluation used **1,670 web-domain-blocked diagnostic**, **2,500 Wikipedia-family diagnostic**, plus **713 legacy train-role** documents. Source manifest SHA `b79f04891ceff6cb2f7ba589a06ae9705bde67eaa740b8d47f03dd16b75fd831`. Private sources are research-only, not legally approved model-training text, nor semantically sealed clean lockbox. All original input/legacy SHA pins and source roles were checked before using any text.

Three trained candidates independently reused original native pretokenizer geometry for Nemotron Lightning, Qwen3.6/Groot shared family, or Ling Tiny, but removed the native NFC normalizer *only from the new student* to guarantee Unicode byte-losslessness; did not change original teachers. All three satisfy EOS0/PAD1, 256 ByteLevel base bytes, exactly 16,126 reachable merged **raw ASCII-only** pieces, contiguous total 16,384 IDs, Unicode roundtrip, negative rejection of learned high-byte piece, source control separation, and serialization re-open checks. The old Ultra checkpoint/tokenizer remain frozen and operational.

Original candidate private JSON SHA:
- `NemotronPreTokBPE`: `367268394f4c50f1854b12a5e24d124724909dbbd09e4e14f91ff1c7e5f37806`
- `QwenGrootPreTokBPE`: `d2bc1670110001a525efbe297c7ecde3fe11f361c65ba5e5f3b54de7ee6c4d33`
- `LingPreTokBPE`: `a781837a3737953278d2958f44a56d33fc8877eac7ff5e27e1f19f06d53f3891`

New original research outputs are write-once/private: `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/active_teacher_ascii_v3_run01`. Aggregate-only `ACTIVE_TEACHER_ASCII16K_COMPARISON_V3.json` SHA256 **`fdd27aa3aecb4a8fb0700fb0239d684a717a2d5477285b6354ba07eec2bb8727`**. The independent `verify_results.py` fully rechecked file hashes, exact 16K/EOS/PAD/bases/ASCII merges/byte invariants, arithmetic, all source cohort denominators, bootstrap source and predeclared gates, and returned `ACTIVE_ASCII16K_INDEPENDENT_OK`.

## Two source-group diagnostics: measured comparison

The three teacher-pretokenizer trained BPEs produced *almost identical* segmentations despite different source pretokenizer metadata. Values below are *student boundary coverage* `C_s` measured against **original native source teacher tokens**. They are NOT teacher soft-label probability masses or teacher quality.

| Source family and split | Frozen Ultra C_s | New source-pretokenizer BPE C_s (range across three) | Relative delta |
| --- | ---: | ---: | ---: |
| **Nemotron, web (n=1,670)** | 91.12% | 90.18–90.19% | **-0.93 to -0.94 pp** |
| **Qwen3.6/Groot, web** | 89.30% | 89.29% | **-0.016 to -0.018 pp** |
| **Ling Tiny, web** | 89.00% | 89.24% | **+0.25 pp** |
| **Nemotron, Wikipedia (n=2,500)** | 88.96% | 86.78% | **-2.17 pp** |
| **Qwen3.6/Groot, Wikipedia** | 87.49% | 86.37% | **-1.11 pp** |
| **Ling Tiny, Wikipedia** | 87.40% | 86.51% | **-0.88 pp** |

**Compression** (raw source ASCII bytes per student token; larger is more compact): Web Ultra **4.1342** versus new variants **4.1434–4.1435** (+0.22%); Wikipedia Ultra **3.9151** versus new **3.8772–3.8773** (**-0.97%**); legacy 713 Ultra **4.3653** versus new **4.3563**. **Every new candidate failed both its own-family gate and multi-teacher gate** on the independent Wikipedia-source diagnostic. Never promote a tokenizer by cherry-picking web-only gains.

Sample paired 95% document-bootstrap intervals with 2,000 draws and seed 20261102 (percent points, candidate − Ultra):
- Nemotron-native BPE vs Nemotron teacher, Wikipedia: **-2.17 pp**, CI **[-2.30, -2.04]**.
- Qwen-native BPE vs Qwen/Groot, Wikipedia: **-1.11 pp**, CI **[-1.24, -0.99]**.
- Ling-native BPE vs Ling, Wikipedia: **-0.88 pp**, CI **[-1.01, -0.76]**.
- Ling-native BPE vs Ling, web: **+0.25 pp**, CI **[+0.12, +0.39]**.
Student token quality, answer coherence, physical N64 throughput and model-specific posterior likelihood are NOT measured.

**Archived controls on same source:** Generic BalancedBPE and historically parked LFM2.5-source pretokenizer BPE were remeasured against original active teachers for comparative design evidence, **not** added to active teacher roster. The generic Balanced variant lost Wikipedia Nemotron C_s **-5.28 pp**, Qwen/Groot **-3.36**, Ling **-1.63**. A source-specific LFM variant is not a valid shortcut for the active cohort and failed the Nemotron source-family gate.

## Interpretation and decision

A pretrained teacher's native **pretokenizer alone** is too weak an optimization lever: new BPE merges re-learn corpus frequency structure, and the same English ASCII training examples produce near-identical candidate vocabularies. The prior teacher-merge subsequence candidates also lost to Ultra. A future **teacher-aware vocabulary optimizer** would need full teacher posterior/byte-event weightings, correct cross-tokenizer likelihood, and an equal-budget new-student quality study, not just alignment/compression. It is not implemented by this test.

**Recommendation:** Keep original **frozen Ultra16K** for all current teachers. Preserve the new tokenizer JSONs only as untrained research controls. A new candidate would require retrained source-clean embedding/head weights and independently validated quality. Never replace the current checkpoint's token IDs with one of these files.

## Reproduction

Using Mac Pro's existing pinned private `tokenizers` / `numpy` environment:

`/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/.venv/bin/python experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_ascii_v3/train_and_compare.py --out /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/active_teacher_ascii_v3_runXX`

This refuses an existing output; use a new versioned folder and preserve the older source. `verify_results.py --dir <private-dir>` contains the independent readback checks pinned to original v3 aggregate SHA. Raw text and tokenizer candidate JSON remain on the private volume; only source and aggregates go into Git/Paperclip. Retain all through at least 2026-11-30. Execution did not need the free RTX4090 because BPE training and metadata alignment are CPU tasks; no teacher model was loaded.
