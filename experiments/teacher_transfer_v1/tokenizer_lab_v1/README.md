# Tensor64 Tokenizer Lab v1

**Execution architecture:** native WRX80 Windows for iterative BPE research and full-head CUDA numerical work, Mac Pro canonical Git/Paperclip control, immutable private original models and tokenizer JSONs. This is a reusable design-and-validation stack, not a deployed student or an inference service.

**Newest experimentally checked alternative:** [six-teacher comparative review](SIX_TEACHER_COMPARISON_20261102.md) and [Mellum source-native merge challenger preregistration](MELLUM_MERGE_CHALLENGER_PREREG.md). The unmodified original teacher merge graph, dependency-closed frequency selection, and its own original pretokenizer achieved **+0.6814 pp design-tune teacher-boundary alignment** with **+1.561% student token count**, and **zero** static first-hop coverage gaps against 537 for selected Mellum V2. It is a new *research alternative*, not a promoted trained student. Independent WRX exact-source ancestor+byte verifier passed. Reused diagnostic panels also favor its boundary alignment, but no fresh source-clean model-quality result exists.

## Latest reproducible source-only alternatives

**WRX native CPU update (Nov 2 evening):** Two additional Mellum experiments are now verified. A preregistered native teacher-merge source-frequency candidate with a **16-byte raw-token cap** kept zero static one-hop gaps while reducing the max stored token length from 48 to 16 bytes at **−0.00150 pp** boundary alignment and only **+0.002045%** student tokens versus uncapped native merges. A second preregistered ablation replaces ONLY Mellum's original Digits+ByteLevel regex pretokenizer with ByteLevel(no_regex), retaining exactly the same 16K vocabulary IDs, raw bytes and original BPE merge graph. It yielded **1.8247× faster native WRX host encoding**, at **−0.05443 pp C_s** and **+0.02284%** token count in same reused design-tune set. Both passed independent source/byte acceptance; neither is trained or promoted. Details and source SHA pins in [RESULTS.md](RESULTS.md).

**N64-compatible decoder vocabulary data:** `decoder_rom.py` and independent stdlib `verify_decoder_rom.py` create/read big-endian 16,384-ID offset-index + raw-byte tables for each source-specific student. Nine outputs on native WRX are 163.8–169.6 KB including header/index/data. Source identity, byte fallback and EOS/PAD empty representation verified per-ID. This is a research *decoder table only*, no BPE input tokenizer encoder, model head, N64 binary linking or physical throughput.

**Native WRX tokenizer CPU profiles:** `profile_encoders.py` on 2,331 same research texts shows host encoding of the teacher-native Digits+ByteLevel(regex) variants is materially slower than simpler ByteLevel(no_regex) variants, motivating the separate ablation. These timings do **not** substitute for N64 host/compiler benchmarks, actual trained student BPB, or GPU teacher soft targets. Private artifacts stay on F: and only aggregate JSONs are in Git.

## Opinionated software stack

| Layer | Implementation | Contract |
| --- | --- | --- |
| Original teacher tokenization | Official Hugging Face fast-tokenizer JSON, SentencePiece for Xing, original model-specific config | Never mutate original IDs, normalization, EOS/turn semantics or source weights |
| Vocabulary learning | Hugging Face tokenizers 0.22.2 (Rust BPE engine) and source-native emitted-piece iterator, limited source-merge selector as alternate | Exactly 16,384 IDs: EOS0, PAD1, 256 ByteLevel bases, 16,126 learned RAW ASCII-only merges, exact Unicode byte fallback |
| Candidate design | Teacher-domain priors, SHA-pinned groupblocked design TRAIN/TUNE, max-token-length challenger, historical Ultra/selected-student controls | No model training with research-only data; immutable artifact SHA, no post-hoc promotion |
| Structural adapter | geometry.py, original HF/SentencePiece raw-byte surface decoding, complete native output to longest student byte-prefix | Every original output class accounted for including specials/unknowns in **explicit residual 16384**; student PAD1/EOS0 NEVER silently assigned |
| Scientific verification | audit.py all-original-head independent byte dictionary + 713 research-only native emissions, context_oracle.py, synthetic tests | Detect context/dummy-prefix corrections, full ID normalization, missing first-hop coverage; never equate static map with exact arbitrary student BPE likelihood |
| Posterior math | mass_reference.py (Windows CPU full-head synthetic mass), gpu_projection.py (Torch CUDA 2.3.1+cu121, gated) | No top-K renormalization, whole source head, full residual/EOS controls, CPU/CUDA equality; real posterior only after separate admitted teacher scoring |
| Evaluation | C_s, C_t, bytes/token, N_student/N_teacher, exact-byte reconstruction, first-hop count, teacher-boundary refinement, max token length, fresh lockbox CE/KD BPB | Structural scores exploratory, do not substitute for trained student quality or physical N64 committed tokens/sec |

## Source and experiment inventory

**Six active research teachers:** Nemotron3.5 Lightning, Qwen3.6-35B-A3B, Ling-3.0-tiny, JetBrains Mellum2-12B-A2.5B-Instruct, Gemma4-26B-A4B and Xing4.0-29B-A4B. **Groot investigated/parked**, all four earlier completed research prototypes preserved. Do not reactivate retired Qwen3.8 or LFM2.5. Current per-model original tokenizer/selected student pins: sources.json for the three new models and teacher_registry_v1 for the original three.

Original source files and full new student tokenizers stay in /Volumes/NVM/Tensor64-Private. WRX uses only temporary private native-ID maps/research research-only corpus from N:\AI_Agent_Runtime\tmp, and writes fresh write-once research artifacts under F:\Tensor64\teacher_candidates. None of those full arrays, private raw texts, source tokens, model weights or CUDA logits are committed to Git/Paperclip.

## Reproduce the verified structural receipts on Mac

Run python3 -m unittest discover -s experiments/teacher_transfer_v1/tokenizer_lab_v1 -p test_geometry.py -q (stdlib-only). Native source maps are built with geometry.py --output NEW_PRIVATE_DIRECTORY using the pinned sources.json. Its original create-only run is /Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/native_geometry_v1_run01. Run audit.py --maps THIS_DIRECTORY --result NEW_PRIVATE_RESULT to independently check every native ID and 713 already-seen ASCII source documents. Run context_oracle.py to verify Xing's SentencePiece dummy-prefix-only correction. See RESULTS.md for SHA-pinned aggregate readback. Set PYTHONPATH to the existing pinned private sentencepiece/protobuf environment on Mac for Xing.

## Run native WRX iterative candidate research

Windows isolated Python 3.12 venv: F:\Tensor64\teacher_candidates\t64-tokenizer-lab-env-v1, with tokenizers==0.22.2, sentencepiece==0.2.1, numpy==1.26.4. No unapproved global install. The first versioned max16 hypothesis is frozen in STUDIO_PREREG.md, Git commit d86487e1. The preregistered native Windows CPU run used studio.py with SHA-pinned private Mellum source/design/current student, --max-length 16 and --prereg-sha. It writes only to a new private output directory; verify_studio.py independently reruns all 2,331 tuning source documents and byte reconstruction. Set RAYON_NUM_THREADS=6 and process priority BelowNormal to preserve other WRX services. Do not run a generic no-rights-clearance corpus from the web for model weights.

## GPU admission and fail-closed behavior

GPU2 is an RTX3090 with pinned UUID GPU-67dee5f9-d668-a5de-60c4-44fc348051f3. gpu_projection.py has a bounded 18-case synthetic full-head CUDA test and an exact Windows exclusive-file CAS update/release of the canonical N: GPU2 lease. Admission requires a free lease, empty Tensor64 queues, no PAUSE_ALL, sufficient E: space, no compute users, correct GPU UUID, thermal/VRAM headroom and the original 24-hour fatal WHEA/Display/nvlddmkm policy. A failed preflight **must not launch CUDA or modify a lease**. The Nov 2 first attempt correctly rejected unreviewed nvlddmkm Event153 records 1310305 and 1307116. No GPU run was admitted; do not introduce broad exemptions, disable checks, or auto-retry. Separate hardware/Board review is required before a new GPU attempt.

mass_reference.py did run successfully on native WRX Python3.15 CPU: all nine synthetic normalized full-head distributions passed total-mass, residual and PAD/EOS invariants. That is numerical reference evidence, NOT GPU throughput or true teacher predictive quality.

## Core correctness limitations and next work

All three full source maps are **structural first-hop mappings**, not conditional exact teacher/student distributions. Mellum and Gemma emitted zero raw-surface prefix mismatches across the 713 research examples, while Xing emitted exactly one document-start dummy-prefix mismatch each; context_oracle.py classifies all 713 as one injected leading space. Fix the source-conditioned BOS byte decoder and qualify EOT/EOS, unknown and orphan mass before any real full-softmax KD. Exact general-case BPE continuation can require several teacher calls, and a byte/EOT auxiliary interface remains a separate evaluation.

Custom student BPE does **not** guarantee N_student(x) >= N_teacher(x) on all inputs. An encoder that tokenizes each native teacher token separately does guarantee the inequality on admitted exact-byte inputs, but requires an original teacher tokenizer at N64 runtime. The practical experiment is to compare the independent 16K BPE and source-boundary-refinement oracle, including N64 cost, source-domain weighting, output-head training and actual BPB/factual quality. Do not force one-hop zero-missing-ID as a proxy for transfer quality.

**Retention and rollback:** all original research outputs are write-once and retained through at least November 30, 2026. New source files are confined to tokenizer_lab_v1, with no new worktree or changes to unrelated agents. Rollback only the scoped commits from this work and any newly created Paperclip document, without deleting original private tokenizers, shared sessions, model reservations, GPU safety logs or other dirty files.
