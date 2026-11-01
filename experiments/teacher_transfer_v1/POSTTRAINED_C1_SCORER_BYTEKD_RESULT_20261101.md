# Scoped C1 post-trained teacher requests and matched student byte-KD loss

**Date:** November 1, 2026 PST. **Mission:** Instruction-teacher distillation and tokenizer transfer, SCO-301. **EVIDENCE:** C1 source data and official post-trained tokenizer/template identities + host-CPU compiler/C++ readback, synthetic numerical Torch student forward/backward. **NO post-trained teacher weights loaded, no real logits, no qualified teacher target shard, no student quality experiment.**

## New concrete native scorer inputs

Source is exactly the separately-owned C1 export from SCO-309/SCO-295, **not a second corpus**:
`/Volumes/NVM/Tensor64-Private/working/convention_curriculum_v1_20261101/ULTRA16K_TRAIN_EXPORT_v1_C1_FINAL_20261101/`, immutable manifest SHA256 `cff97d4a5053119befe47723db1f87966ae1aaac53777fe01a864086f6d57708`. It contains 21 accepted-for-teacher-scoring TRAIN records, 1,266 native Ultra16K tokens, 733 assistant/EOS labels, six fact families, zero teacher scores; all `accepted_for_training=false` and `global_source_disjointness_certified=false`. Existing independent source review and known global-evaluation residuals continue to constrain claims. The script reuses `verify_curated_native_v1.check` and replays original C1 tokenizer/assistant loss masks.

`posttrained_c1_scoring_requests_v1.py` compiles real official native teacher chat contexts (not Base tokenizer or a fake no-thinking switch) into the **existing binary T64RQ002** for both exact post-trained teacher candidates, with a private read-back-verified row-index sidecar. Each row includes original source/critic/lineage hashes, student absolute token index, teacher gold-next-token ID and actual logit request position, original answer-byte prefix SHA, native prompt SHA and explicit training ineligibility. Student-visible messages are the only teacher-visible context. Neither quoted source passages nor reviewer notes are inserted.

For the 21 records there are **26 approved assistant turns**. Twenty-five use the official `add_generation_prompt`; one assistant-only original-fiction prose record uses the official empty-assistant template with its EOT stripped, followed by a strict token-prefix identity check. The source answer byte stream is reconstructed from each teacher's actual BPE ByteLevel vocabulary and equals the full original UTF-8 answer exactly. Student content token IDs are independently compared against `train_ultra.bin` and masks. Ordinary score requests are emitted *only* at common, UTF-8-valid byte-prefix boundaries. All request gold IDs equal the native teacher's next token after the requested position. The terminal gold EOT is kept **diagnostic-only**, not automatically mapped onto student EOS.

**Crucial native serialization correction:** Ultra trains on `answer + "\\n"` as separate content, then Ultra EOS=0 at the final document end. Nemotron/LFM instruction templates instead terminate assistant content with native `<|im_end|>`, followed by a template newline. These are not the same prediction event. The 26 student answer-suffix newline/cross-boundary positions and 21 Ultra final EOS targets **remain CE-only** until a separate termination-calibration experiment proves compatibility. Source role history is serialized in each teacher's native chat format. Special text inserted into a teacher answer fails closed.

| 21 scoped records / 26 turns | Nemotron 3.5 Lightning BF16 official tokenizer | LFM2.5-8B-A1B official tokenizer |
|---|---:|---:|
| Non-newline answer content student labels | 686 | 686 |
| **Verified strict byte-aligned content positions** | **632 (92.13%)** | **639 (93.15%)** |
| Rejected unaligned content positions | 54 | 47 |
| Rejected non-UTF8 intermediate boundaries | 0 | 0 |
| Student synthetic newline/cross-boundary excluded | 26 | 26 |
| Separate native teacher EOT diagnostic rows | 21 | 21 |
| Total actual scorer rows incl EOT diagnostics | 653 | 660 |
| Teacher native input tokens across requests | 1,554 | 1,370 |

Family-specific coverage:
- Nemotron: controller FAQ 151/162, N64 history 150/170, tides 80/82, convention fiction 54/55, lantern fiction 70/77, Ultra owner policy 127/140.
- LFM: controller FAQ 149/162, N64 history 150/170, tides 82/82, convention fiction 55/55, lantern fiction 75/77, Ultra owner policy 128/140.

**Private create-only artifacts**
- Nemotron: `c1-native-nemotron-001/MANIFEST.json` SHA `b9a14b8deb4b2f1fc5549054884fb92ac19481bb35aa85e79931a67d99096be0`; binary `requests.bin` SHA `36e75c5231d7b8edc31e7d836c7762bd4f0ec022139d3a2a2ea2d5da4e69a9c5`.
- LFM: `c1-native-lfm-001/MANIFEST.json` SHA `b8ab051f2abccdda6c9cccdf2dcb666ab4d29f79d2b46eae2014cd800a127742`; binary `requests.bin` SHA `ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9`.
- Root: `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101`. Private row index links original C1 source/candidate/reviewer SHA to each requested logit row and its byte-prefix boundary. Raw student/teacher visible text remains in C1 source, not checked into Git.

**Native consumer proof:** `lightning30b_package/src/c1_request_readback.cpp` compiled with native Apple M2 target (`-O3 -mcpu=apple-m2`) and loaded both complete request binaries using the same `cache_format.hpp` reader used by the existing native scorer. Result Nemotron PASS: 26 requests, 653 rows, 632 exact teacher-forced ordinary golds, 21 terminal diagnostics. LFM PASS: 26 requests, 660 rows, 639 exact ordinary golds, 21 terminal diagnostics. Binary SHA `ae763520f3a22290ff979ddf2812d80595507b5ec9c415cee83e50c927abb828`. All eight C1 Python tests passed, including live C1 independent recompile, full original C1 mask, truncated/corrupted binary rejection, incorrect role/gold rejection, and raw UTF-8 boundary checks.

## Strict conditional next-byte loss, not an unverified terminal equivalence

Prior `instruction_posttrained_firstbyte_kd_v1.py` proved that 258 disjoint event classes preserve source mass: 256 possible first emitted bytes, teacher-native EOT, and unresolved specials/holes. **That proves a partition, not that unlike EOT conventions are semantically identical.**

New `posttrained_byte_kd_torch_v1.py` takes the exact Ultra16K output logits and a complete, source-scored teacher 258-event target at **the same verified student-visible answer-byte prefix**. It uses FP32 full-vocabulary softmax, differentiable scatter to ordinary next-byte classes, and separate conditioning on continuing an ordinary byte. Teacher EOT+unresolved probability is observed and, by default, rows with >5% excluded mass are rejected. Student EOS/PAD receive NO shared byte event supervision, and CE retains those labels. Missing/zero KD dose is an error, not a valid success claim. Student CE/KD loss refuses any target on user, padding or Ultra EOS. This target is an **aligned auxiliary teacher signal at compatible visible-byte prefixes**, not a proof that source and target role-format histories induce identical full predictive distributions.

All **eight Torch numerical tests passed**: full 16K softmax mass, differentiable gradients, zero loss gradient on masked roles, source EOT-mass rejection, source target format refusal, BF16 stability, independent NumPy byte-CE agreement, pinned production student event-map checksum and CE-only invariance.

**Real canonical student scratch smoke (synthetic data only):** `run_posttrained_byte_kd_student_smoke_v1.py` instantiated the actual `T64CSHybrid` model with a tiny scratch config, ran two matched, CPU-only forward/backward+optimizer arms from identical initial weights: CE control and CE + 25% synthetic next-byte KD. Both produced finite gradients and updated parameters; CE dose=0, synthetic KD dose=15. Private receipt SHA `101d29403e2f01193bb8f9f9e1a3fdbd69e98914a8d50164cb2f8db3648d7126`; wall 2.48 seconds. No C1 content trained, no real teacher logits, no checkpoint, no scientific student quality or N64 performance claim.

## Science and open questions

- Phan et al., *Cross-Tokenizer Likelihood Scoring Algorithms for LM Distillation* (ICLR 2026), https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html , gives exact subset-BPE and general-case algorithms. Ultra is not a proven ordered merge-prefix subset of LFM; do not use shortcut as exact.
- Wang et al., *Byte-Prefix Marginalization* (2026), https://arxiv.org/abs/2607.22334 , motivates first-hop map and continuation treatment; published claims on other models/tasks do not establish its fidelity here.
- Singh et al., *Cross-Tokenizer LLM Distillation through a Byte-Level Interface* (ACL workshop 2026), https://aclanthology.org/2026.customnlp4u-1.9/ , motivates temporary byte auxiliary supervision; improvements are task-dependent.
- Post-trained LFM published official GGUF support: https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF . Post-trained Nemotron inference official unspeculated mode: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 . GGUF token-ID parity with official HF tokenizer **not verified** yet; require exact native prompt tokenization parity before using any GGUF scorer. Nemotron BF16 official model config EOS=2 and native chat EOT=11 stay distinct.

## Actual external blocker and next runnable experiment

Mac Pro hosts active Maya and Qwen heavy-model slots; WRX80 two RTX 4090s currently serve other loads, and the earlier `nvlddmkm` 153 safety event is not dispositioned. 8-GiB connected MBP is not a suitable LFM8B BF16 host. **No teacher model was loaded or GPU/SC64/reservation disturbed. No Runpod spend.** Existing SCO-299 cloud remains conditional on authenticated fresh cost, qualified experiment and independent crash-safe pod termination.

**Next** (existing owners): SCO-295 should run one safe post-trained teacher under exclusive lease or budgeted cloud, verify GGUF/HF full native input-ID parity, score the existing T64RQ002 rows with unspeculated next-token full logits, record actual EOT/unknown residual mass and mask eligibility, and produce a read-back-verified 258-way target shard. SCO-302 should plug that shard into the new strict conditional byte loss, preserve original C1 source-family boundaries and training disjointness approvals, report actual nonzero KD dose, and compare quality against matched CE. SCO-339 needs a source-disjoint baseline text/quality readout first. Healed teacher vocabulary is still optional only after valid-target or student-quality evidence shows the native adapter fails. Source C1 remains **scorer-only**, not training approved.

**Retention:** Keep all immutable private native input/target preflight and synthetic smoke receipts until November 30 and final reconciliation; do not copy raw C1 source or user/private tokens into Git.
