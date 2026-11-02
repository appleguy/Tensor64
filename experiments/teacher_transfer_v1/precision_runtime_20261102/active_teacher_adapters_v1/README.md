# Executed active-teacher native full-head → Ultra16K static adapters

**2026-11-02, Mac Pro CPU only, HOST/UNCLEAN.** Source code frozen before outcome in Tensor64 commit `0e5bbe52`. New map files contain native source token IDs only and remain in the private original Tensor64 research volume. No GPU, weights, teacher logits, student training, or private prompt contents were opened/copied. This is static mathematical preparatory work for teacher-specific BPM, not operational full-logit KD.

## Scope / precise input identities

The three original **active** native tokenizer families cover all four active models: Nemotron Lightning, Groot/Qwen3.6 (same original tokenizer), and Ling Tiny. Frozen Ultra is the trained student. Three untrained ASCII16K contenders from the independently verified `active_teacher_ascii_v3` run are included as counterfactual student heads.

| Original teacher family | Native output-head entries | Original ordinary source IDs routable by first-hop bytes | Source special/unknown IDs to explicit residual (by default) | Native stop/EOS ID(s) requiring verified answer-turn policy |
| --- | ---: | ---: | ---: | --- |
| **Nemotron 3.5 Lightning** | **131,072** | **130,072** | **1,000** | Config EOS2, generation EOS [2, 11]. Do not assume both mean Ultra answer EOS0. |
| **Groot-19B / Qwen3.6-35B** | **248,320** | **248,044** | **276** (26 original added controls + 250 output-head slots) | Generation EOS [248046, 248044]. Native answer-end differs from document/pad event. |
| **Ling-3.0-tiny** | **157,184** | **156,891** | **293** (262 added controls + 31 output-head slots) | Model config EOS156895, PAD156892. |

All special IDs remain in **explicit residual target16384** by default until a source-context-specific answer-end mapping is qualified. Ultra PAD1 receives zero. **Do not confuse numbers of residual *output IDs* above with actual residual probability mass**; actual complete teacher logits have not been measured for these active models.

### Longest raw-byte prefix mapping / exact source-class coverage

The source `build_native_bridges.py` constructs the longest compatible ordinary Ultra student byte-prefix map for each original ordinary teacher output ID, classifies special/unknowns, explicitly validates full 131K/248K/157K head widths and preserves the student EOS0/PAD1 controls. It produces a *private map* for each of three teacher families × four prospective student tokenizers. The full source output is accounted exactly once and every emitted token of the pinned 713 legacy ASCII research excerpts maps to a compatible ordinary byte prefix.

| Teacher | Frozen Ultra: ordinary student IDs with **zero** first-hop source mapping | NemotronPreTokBPE | QwenGrootPreTokBPE | LingPreTokBPE |
| --- | ---: | ---: | ---: | ---: |
| **Nemotron 131K** | **0** | 848 | 858 | 858 |
| **Qwen/Groot 248K** | **175** | 732 | 734 | 734 |
| **Ling 157K** | **122** | 508 | 510 | 510 |

**Finding:** the trained Ultra16K vocabulary is remarkably well represented by original full teacher *vocabularies*, especially Nemotron; the new corpus-derived 16K candidates yield many more ordinary student tokens without any direct native teacher-token prefix route. This favors **preserving Ultra while improving the probability adapter**, not replacing trained embeddings.

**Important limit:** “zero incoming” means no *single native teacher output token* is sent directly to that one Ultra ID under this static map. It does NOT mean the teacher cannot produce those bytes via a chain of native tokens, nor that those IDs have zero exact conditional probability. The results do not establish posterior mass conservation after conditioning on partial teacher bytes, EOS handling, or student-quality performance.

### Verification and receipt

The original full source mapping was created under the private versioned directory:

`/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/active_teacher_adapters_v1_run01/`

Aggregate source-only output `ACTIVE_SOURCE_TO_STUDENT_BRIDGE_AGGREGATES_V1.json`: SHA256 **`568ca9e9f2259c3c3a52b27974bc1547133d0470cc57c6666925bf18f58af8c1`**. Each private teacher→student map has its own exact SHA pin in that aggregate; the aggregate alone is safe to add to Git/Paperclip, **not** the 12 native ID arrays.

A separate independent `verify_full_maps.py` recomputed the longest compatible student byte prefix using a **byte-string prefix dictionary, rather than the producer's trie**, across **2,146,304 native source output IDs**, checked original tokenizers and student SHA pins, stop/residual and student PAD/EOS, all full-output-ID class counts, and synthetic full-head softmax conservation at 3 temperatures. It returned **`INDEPENDENT_NATIVE_BRIDGE_MAPS_OK`** with zero errors. Verification is CPU source geometry and synthetic mass math, not a real teacher scoring pass.

## Correct integration rules for a distillation scorer

1. Pin full model GGUF/Safetensors/teacher tokenizer/native EOS IDs, and verify a **one-physical-GPU fully VRAM-resident** source model with no CPU expert/layer offload, no second GPU, no new standing inference reservation, and a real positive memory margin under current Paperclip supervisor/CAS/driver/WHEA/PAUSE/SC64 safeguards.
2. Produce teacher logits at a **verified common decoded-byte prefix** with its own original chat/no-thinking template. Teacher normalizers differ (Qwen/Groot and Ling have NFC). For source-normalized prefixes, direct raw-byte equality cannot be assumed.
3. Normalize over **every original native output head entry** (131,072/248,320/157,184), including source specials and orphan classes; track the original temperature, quantization and dropped/masked logits. **Never top-32-only renormalize**.
4. Apply the native first-hop byte map and **explicit residual**. Attribute answer end (student EOS0) only after a separately verified context-specific native EOS/EOT policy; never forward native PAD to student PAD1.
5. For student tokens longer than the teacher's first native emitted piece, use **general-case BPE likelihood recursion / conditional teacher forwards** or a calibrated bounded approximation with omitted mass; a first-hop prefix cannot make an exact claim. A teacher token longer than the student's gold token can also cause a first-hop gold-ID mismatch while its decoded-byte prefix probability is high.
6. Compare matched teacher probability events and baseline student supervision, not tokenizer string overlap alone. **Sequence-level CE** on source-qualified final answers is the universal low-risk baseline. For heterogeneous special rules, use a byte-level auxiliary student loss or span-aware GOLD/ULD/SeDi/E-SCOT as independent controls, with no claimed Tensor64 gain until matched experiments.
7. Distillation new-source and current student source-role gates remain unchanged (C1 scoring-only, private-research-only 27K data not student training). **Zero GPU training permission** arises from this static map.

Reproduce with Mac Pro existing private corpus venv:

`.../.venv/bin/python experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_adapters_v1/build_native_bridges.py --out /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/active_teacher_adapters_v1_runXX`

`verify_full_maps.py --dir <private-output>` independently checks original source bytes. Both outputs are **create-only**; retain original private maps through at least 2026-11-30. For a new full teacher model scorer, create a separate versioned task under SCO-301/SCO-396 and keep this output immutable.

## Decision

**Frozen Ultra16K is the clear static bridge/control choice for all current active teachers.** Never interpret that as Nemotron best quality, a zero-residual actual distribution, a measured 24GB teacher model fit, or permission for student head remapping. The highest-value future research is real **full-head native BF16/quantized probability calibration and canonical multi-token completion** on source-qualified scoring rows, then equal-budget student CE vs KD on separately permitted training data.
