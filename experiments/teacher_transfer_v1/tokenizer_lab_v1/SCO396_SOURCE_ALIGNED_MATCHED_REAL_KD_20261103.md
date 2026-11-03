# SCO-396: source-aligned real Mellum teacher and matched CE-versus-KD

**Executed November 3, 2026 Pacific** in existing Mission f40a7b19-c5de-42db-b44f-091e60b48e08 and existing [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396). Native Windows WRX80 GPU1 RTX4090 scored source-pinned original TRAIN prefixes; independent GPU2 RTX3090 executed matched CE-only and CE+real byte-KD arms. No new Mission, Lead, worktree, paid inference or persistent teacher service. Private texts, teacher heads, tokenizer JSONs and model checkpoints remain off Git and Paperclip, preserved through at least Nov 30.

## 1. Source lineage, original roles, and leakage controls

The previous source-pinned filtered HuggingFaceTB/smol-smoltalk TRAIN-only example pool was used, not the separately withheld TEST split, C1 scoring-only data or the 96-example Tensor64 diagnostic. Selected Mellum student 16,384-ID ByteLevel BPE SHA-256 **cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582**; original Mellum teacher native BPE SHA **58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a**.

Write-once corrected source selection: F:\Tensor64\teacher_candidates\t64-sco396-aligned-train-select-20261103-run02. Four TRAIN dialogues from two original named source families, **two smol-magpie-ultra-short and two smol-contraints**; **437 original UTF-8 answer bytes**. Four INNER_DEV dialogues from a third named original-TRAIN family, **openhermes-50k**. Private exact source selection SHA **7ca6dba9d2ebfc5a38d860bf06cc3ba23b43487efce06061f050f4a94b8d6de1**, aggregate SHA **922234d9ff9056e30511beee13aac10a08cdc55a9e2564a945f095927dc17ebb**. Source-family disjointness and exact digest separation passed. This does NOT certify independent semantic/evaluation-lockbox disjointness or release-grade rights.

**Corrected native role assumption:** source Mellum ID27 is chat start <|im_start|>, ID28 is turn end <|im_end|>, ID0 is <|endoftext|>. The older assumption that ID0 starts each chat turn was FALSE. Earlier GPU1 attempt rejected role counts and preserved its failure. A later attempt rejected a selected original user prompt containing its exact reference answer, preserving the partial original result. Source selection V2 explicitly excludes that answer leakage, with six positive/negative native role tests. No failed original was overwritten.

## 2. GPU1 original TRAIN full-head teacher scoring

Original JetBrains Mellum2-12B-A2.5B-Instruct Q8_0 native source weights, previously SHA-pinned publisher GGUF, official verified Windows CUDA llama.cpp b12065; independent target GPU1 UUID GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9. Four original TRAIN first assistant-answer positions scored with **native original official chat template**, parsed original special role IDs 27 and 28. The original selected STUDENT decoded the same literal rendered UTF-8 prompt **byte-for-byte** and its reference answer was absent from the teacher scoring prefix. The student's role delimiters are still **ordinary UTF-8 byte tokens**, not native dedicated student special IDs. Consequently role labels and visible bytes agree, but native role-token semantic equivalence is NOT proven.

Every original source head has all **98,304 unique native classes** and full mass before serialized-logprob rounding correction and before any conditionalization:

| TRAIN | Family | Original source mass, unrenormalized |
| --- | --- | ---: |
| T0 | smol-magpie-ultra-short | 1.000016514 |
| T1 | smol-magpie-ultra-short | 1.000062759 |
| T2 | smol-contraints | 1.000021184 |
| T3 | smol-contraints | 1.000017175 |

After full-head coverage was checked, each row was converted to the **256 next-byte + source EOT28 + other-control residual (258 event) TRAINING-ONLY interface** and normalized solely to remove the explicitly recorded finite-logprob serialization drift. No truncated top-K was ever normalized as the full native head. Original source ID28/EOT stays distinct from student EOS0. A KD label is one real first-next-source-token byte marginal at an answer-prefix position, NOT the exact conditional likelihood of a whole multi-native-token STUDENT token. Original teacher Q8 vs BF16 predictive fidelity remains untested.

Backend GPU1 model tensor log verified **29/29 model layers offloaded**, original embedding, expert bodies and output head on CUDA0, **zero CPU model-weight buffer**, peak physical GPU1 VRAM **12,836 MiB** and positive headroom. The one-shot bearer-authenticated loopback service exited and the canonical GPU1 CAS lease returned to free.

Private original GPU1 output root: F:\Tensor64\teacher_candidates\t64-sco396-gpu1-source-aligned-train-20261103-run03

- TRAIN_TEACHER_SCORING_AGGREGATE.json SHA **164ab33e48f68e06c644bb84d095f727a91617c755ba60e5d1167642e9eb313b**.
- TRAIN_ALIGNED_REAL_TEACHER_EVENTS_PRIVATE.json SHA **f59585f4c9ccefb7a903cc92952ff861d0668a75f5c2e78351358d8947b501ba**.
- Four complete 98,304-class private original source-head JSONs each hashed and retained.

## 3. GPU2 actual matched real CE versus positive-dose KD

Both arms independently reset from **exactly the same original initial checkpoint**. Real Tensor64 T64CSHybrid 151,336,448 parameters: width512, four shared physical blocks repeated four loops, MoE32 top2, Engram131071 slots, tied rank128 native 16K student head and INT4 fake-QAT on all steps. Both used the same original TRAIN four answer strings (**437 raw answer bytes**, 779 official rendered prompt bytes), source groups, deterministic order, initial weights, optimizer, assistant-only CE mask/EOS0 labels, batch schedule, and four CUDA steps. The CE-only control computed the full 258-event real-teacher/student KD projection as a **zero-weight shadow**; the KD arm applied 0.25 positive real-KD weight on one source-aligned next-byte position in each step. This matches intended loss-compute/forward/backward graph and source byte budgets, not independently measured identical GPU FLOPs.

| Metric | CE-only | CE + 25% real byte-KD |
| --- | ---: | ---: |
| Initial fixed 4-document INNER_DEV CE nats/token | 9.7224298 | 9.7224298 |
| Final INNER_DEV CE nats/token | **9.6144990** | **9.6124531** |
| Positive applied real teacher KD source positions | **0** | **4** |
| Original TRAIN answer bytes | 437 | 437 |
| Per-arm optimizer steps | 4 | 4 |

Difference **0.0020459 nats/token** in favor of KD on just four INNER_DEV documents, INSUFFICIENT for selection or evidence of improved coherent English. Fixed TRAIN-probe final CE was 9.3885712 (CE-only) versus 9.3913765 (KD), further illustrating why no quality win can be concluded. Peak PyTorch GPU2 reserved **3,410 MiB**. Native role and source next-byte alignment checked; student has no dedicated native role controls. No teacher/translator runtime weights added to N64.

Private matched GPU2 original output root: F:\Tensor64\teacher_candidates\t64-sco396-gpu2-real-byte-KD-paired-20261103-run02

- MATCHED_REAL_CE_KD_RESULT.json SHA **3f97b73b14d8f2143407beea2f73ac41182fdbbbad83b1d2a5b49f8ad37da79b**.
- IDENTICAL_INITIAL_MODEL_PRIVATE.pt SHA **477b30007bee6ce7fab73f9e558bcd901352dfa041cf615e7a9da86a87e5daeb**.
- CE_ONLY_PRIVATE_STUDENT.pt SHA **f76bfc48380baa4f98a91a495c8fb41c992e5bf54e1f094c2dbdc27bc41d239d**.
- CE_PLUS_REAL_KD_PRIVATE_STUDENT.pt SHA **f682baddeb0a7780810b4e809dd3d3dde264ff988f39faa32e5a847516351a0e**.

An initial GPU2 attempt failed before optimizer step because a gradient audit helper was imported from the wrong module. Its original initial checkpoint/failure receipt were preserved, CAS lease released. A new separate source version implemented the exact local five-component gradient check and passed four negative/positive unit tests before the successful run.

## 4. Independent audit, limits, next cursor

A separate native Windows CPU implementation re-read **all four actual complete teacher 98,304-class distributions**, decoded original source byte pieces, recomputed original EOT and 258-event probability vectors and compared to the actual labels used on GPU2. **Maximum absolute discrepancy 1.8041124150158794e-16**. It checked original source family/digests, visible user/assistant role byte prefixes, selected 16K student decoding and SHA hashes of both trained models and common initial checkpoint. Original independent report at F:\Tensor64\teacher_candidates\t64-sco396-independent-audit-matched-real-KD-20261103-run01\CPU_AUDIT_RESULT.json SHA **f8f65b95f25b70c614a12555a54275b9819f49e6ed5d879fb965ecfd050f8810**. Native Windows tokenizer lab **102/102 tests passed**.

No physical N64 model output, complete standalone student-only input tokenizer/ROM, factual/coherence benchmark, independently decontaminated evaluation, exact multi-native-token teacher conditional continuation or Q8/BF16 fidelity was proven. The 151M QAT student's raw INT4 weight floor remains **72.16 MiB before scales**, above a flat 64 MiB cartridge; banked-ROM or a smaller student remains necessary.

Both GPU1/GPU2 **canonical independent exclusive-file CAS leases returned to FREE**; GPU0 DeepSeek ~22,560 MiB remains running and untouched despite stale GPU0 free ledger. Queues empty, PAUSE_ALL absent, no remaining llama server, no host driver reset, WSL, paid inference or agent shutdown. Preserve original failure and successful private outputs until at least Nov 30. Do not overwrite other agents' dirty work.

**Next owner: existing SCO-396 Lead/Training owner, no duplicate.** Expand source-aligned teacher scoring to multiple genuine assistant-output prefix positions with explicit teacher/native student role handling and first-byte continuation correctness; run larger matched CE/KD with source-/semantic-clean heldouts, equal original bytes and real effective compute, independent original-byte BPB, factual/fluency/EOS/repetition and native role tests. For true whole student-token likelihood, implement bounded multi-native-token continuation rather than extrapolate one-next-source-token byte marginal. Then design N64-flat/banked-ROM memory-compliant student and measure actual physical committed English characters and tokens per second.
