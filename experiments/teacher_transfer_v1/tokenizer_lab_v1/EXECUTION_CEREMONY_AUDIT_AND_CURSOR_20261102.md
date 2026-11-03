# Tensor64 teacher-specific tokenizer execution audit and live cursor

**Owner request:** November 2, 2026 Pacific, continued in the existing Mission **f40a7b19-c5de-42db-b44f-091e60b48e08**, existing lead [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396), **M — Models & Quality** portfolio lane. This file is the short operational cursor for the tokenizer/distillation effort. It does not replace original source receipts, native ABI, six-teacher registry or main Tensor64 SPEC.

**Standing owner interaction and feedback rule:** End **every** Chat turn with a selector of executable continuation options, recommended action first. Ask no more than four genuinely decision-changing multiple-choice questions; do not repeat answered owner decisions or turn low-risk authorized work into permission ceremonies. After answers, update the source cursor, existing native Mission goal and SCO-396 document with the actual approved bypasses. A proposed bypass stays a proposal until owner-confirmed unless already authorized in SPEC.md or current owner direction.

## Current goal and irreversible requirements

Build a source-qualified teacher-to-student learning path leading to **coherent, factual, charming standard-English user-visible dialogue generated on a physical N64 at >=1.0 committed tokens/s**, with useful chars/s, correct EOS/turn behavior and no host-executed token conversion. The physical N64 uses **only the final student** input tokenizer, 16K-native embeddings/head, controls and direct decoder. No original teacher tokenizer or projection runs on-console. Arbitrary UTF-8/Markdown/code/math and LLM thinking/role/control tokens remain **representable**, even though the learned merge/training distribution should prioritize normal English. Original selected six teacher students and source teacher vocab/IDs/weights stay unchanged; any new control-ID allocation requires a separately versioned student and measured head budget.

**Keep:** real exclusive GPU CAS leases; active per-device process/VRAM/UUID checks; host-specific queues and PAUSE_ALL; SC64 physical lock; live DeepSeek GPU0 ownership; no unapproved spend; original raw/checkpoint protection; true TRAIN versus selection/confirmation/lockbox isolation; reproducible output labels and model/student ID checks; one fully resident 24 GiB GPU per **accepted teacher** unless owner changes that explicit rule; source-specific native EOS/EOT, tokenization and conditional probability correctness. Device failures are diagnostics requiring response, not license to ignore actual faults.

## Verified as of last live read (not standing reservations)

| Evidence | Actual state | Claim boundary |
| --- | --- | --- |
| WRX80 GPU0 RTX4090 | 22,558 MiB, 98% occupied by existing DeepSeek; lease ledger incorrectly FREE | Do not touch/restart GPU0; ledger alone not occupancy |
| GPU1 RTX4090 / GPU2 RTX3090 | 50 / 0 MiB; both native CUDA synthetic full-head jobs passed 18/18 on Nov 2; leases FREE on fresh read | **CUDA math proven**, not model inference/trained quality; no current launch reservation |
| Queue/pause | Tensor64 pending/running empty, PAUSE_ALL absent | Recheck just before future compute |
| Git | c478e69c CUDA, c1d63dd2 English SFT pilot, 2e882c5d API compatibility; 18 unrelated tracked modifications preserved | Do not stage unrelated working paths |
| Teacher programs | Six research teacher families active, Groot parked; six distinct **untrained** selected 16K BPEs | None is a trained teacher-derived student |
| SFT pilot | 9,600 deterministic dialogues, 3,370 plain-answer candidates, 4,846 structured optional, 1,384 Unicode optional | Not a language-ID/rights/eval-disjoint sample; 2,680/3,370 from one source |
| English Mellum compression | Selected V2 2,674,463 tokens vs original-native-merge 2,731,167 (+2.12%) on 11.95MB assistant bytes | Exploratory deterministic sample; not CE/KD, intelligence or physical performance |
| Mellum2 Q8_0 GGUF | publisher file 12,925,416,096 bytes, SHA pinned; GGUF metadata 98,304 output head, 28 blocks, 64 experts/8 active | **No** proven runtime compatibility, full 24 GiB residency, stop/EOT or real logits |
| Paperclip SCO-396 | BLOCKED, original assignee non-invokable, no checkout/execution, >200 prior comments/156 runs | Board must repair original assignment; do not duplicate Lead |

Original source SHA receipts and command-level methodology: GPU12_NATIVE_CUDA_RESULT_20261102.md, ENGLISH_SFT_STRATA_AND_COMPRESSION_20261102.md, PLAIN_ENGLISH_TOKENIZER_DESIGN_20261102.md, TEACHER_MODEL_REGISTRY.md and SCORE/teacher runbooks.

## Ranked progress bottlenecks

**B0: No real student learning-quality outcome.** The project has many static first-hop and tokenizer-boundary experiments but lacks a source-qualified, matched CE-only vs valid conditional KD student model in each selected native ID space. Run a **small, bounded CE-only student canary now** using existing private research authorization and a separately held-out validation role, then extend with teacher signals. The six source teachers are parallel research candidates, NOT six prerequisites before the first student. No source teacher input/output ID may be relabeled as a new student head.

**B1: No accepted post-trained teacher full-head scorer.** The GPU CUDA experiment was synthetic. Mellum checkpoint metadata is verified, but no compatible native inference program/one-GPU fit, final-answer mode, source stop semantics, quant fidelity or complete native logits are accepted. Building/admitting one verified teacher runtime on GPU1 is the next independent GPU action. GPU2 can train a small student independently. Do not infer a model-quality result from the synthetic CUDA mass oracle.

**B2: Agent execution unavailable.** SCO-396's original assignee/Board recovery remains unresolved. No automatic agent wake/retry storm or duplicate issue/agent. Chat-mode authorized engineering and a stable Paperclip document are the currently working path.

**B3: Quality corpus/source roles and special-token ABI not settled.** Existing SmolTalk private TRAIN is large and owner-authorized for *private* experiments with documented residual license risk; it is neither release authorized nor automatically semantic-disjoint from validation. The 3,370 core sample is strongly source-skewed. Build fresh family/semantic-separated evaluations (preserve all old lockboxes) and compare **English-heavy mixed** versus strictly plain-English sampling, while allowing markup/thinking/controls. Historical EOS0/PAD1 baseline must not be claimed to implement new dedicated BOS/EOT/role/think IDs. Resolve native control manifest for a NEW separately versioned 16K student before scoring its stop/channel behavior.

**B4: No actual N64 student input encoder.** Nine decoder-only ROM vocabulary tables exist, but no linked, physically exercised standalone BPE input encoder or N64 end-to-end throughput. Develop this in parallel with, not before, training and teacher work.

## Ceremony removed by existing owner authority, without needing another approval

1. **Historical Windows corrected WHEA/Event153 log veto:** The old 24-hour global gate is inappropriate for new work. The task-scoped tokenizer CUDA harness now passes actual hardware safety on GPU1 and GPU2 and preserves live leases. Original SCO-301 supervisor remains a *historical SHA-pinned artifact*. It and its receipt verifier still encode a 24-hour event-zero requirement and a source hash; it cannot simply be re-used as the future SCO-396 launch gate or modified in place without breaking old receipts. Build a NEW device-scoped controller using canonical CAS, current GPU/queue/PAUSE and task-local receipts, not an old fixed-record exclusion list. Do not erase Windows logs or suppress actual CUDA failures.
2. **Routine per-GPU owner consent:** Already granted for isolated GPU1 and GPU2 reversible experiments. A free CAS row alone never confers GPU0 ownership. No further 'permission ceremony' is needed when task-scoped correctness checks pass.
3. **Release-grade rights proof before private research TRAIN:** Superseded by owner 2026-10-11 private research authorization and SPEC.md: unknown acquisition or licensing labels are RESIDUALS, not private experiment stop signs. Still record source/revision/hashes, exclude locked evaluations from TRAIN and never treat private results as redistribution/release clearance.
4. **Every micro-ablation as a formal publication/prereg gate:** Use a short hypothesis, unique provenance, bounded budget and artifact receipt for reversible exploration. Independent source/semantic lockbox, explicit prereg and replication are for confirmatory **promotion**, not every low-cost exploratory idea. Preserve old write-once evidence without rewriting its history.
5. **Teacher-boundary C_s/one-hop-zero as a quality gate:** Never a student-quality surrogate. The selected Mellum V2 compresses the sampled English assistant text better than three zero-first-hop alternatives. Promote by matched model outcomes and physical throughput.
6. **Fixed raw 16-byte token maximum:** Historical exploratory arm only; no blocking cap. Compare 16/24/32/48/uncapped only where expected to discriminate a real design, not all five before any model training.
7. **Per-comment Paperclip wake/recovery churn:** Issue has >200 comments, many repeated Board notices, and a non-invokable assignee. Keep a **single mutable current cursor document**, fewer substantive result comments; Board chooses recovery. Never create duplicate work or spam issue comments.

## Safeguards to evaluate for overbreadth, not silently bypass

- The current synthetic GPU harness rejects work if **either Tensor64 pending OR running queue has any entry**, regardless of which GPU owns it. This can deny an independent GPU1 job because of unrelated GPU2 work. Preserve queue arbitration; replace global emptiness with a **validated per-device running-conflict check** only after inspecting the actual queue schema and recovery receipts. Keep the target's CAS lease and real process checks. Also investigate WDDM GUI process allowlisting and upper idle thermal limits against actual failure evidence.
- Old SCO-301 launch header cryptographically pins an old GPU-only gate, exact approval list and rolling event-query provenance. Reusing it with altered source or fake receipt fails correctness. Reimplement a *separately versioned and tested* SCO-396 gate with legitimate live safety, never forge an old receipt.
- The 16,384-ID assumption may be expensive for N64 head/embedding and 1 tok/s, but changing selected student geometry is a different model comparison. Ask owner before making an 8K/12K **separate experimental control** a priority.
- Private-data lineage checks and short quality tests can be staged without release-grade paperwork. **Real** semantic/heldout disjointness remains the only route to independent acceptance.

## Self-audit: errors and overclaims to avoid repeating

- Earlier phrasing 'standard English ASCII only' was overly restrictive. User clarified Markdown, thinking and LLM control tokens MUST remain representable. A style flag is not a vocabulary failure. The offline syntax fixtures show raw-byte representations, **not** dedicated student native control IDs.
- Calling a complete synthetic output-head CUDA scatter an 'exact teacher adapter' would be false: both source logits and teacher-to-student static mappings lack genuine teacher conditional continuation, source normalization and native EOS/EOT qualification.
- 18 cases/GPU and 2.224ms vs 2.78ms median on tiny synthetic shapes do not prove GPU1's long-run stability or large teacher performance, despite the owner's preference for GPU1.
- 35% plain-output fraction is NOT a representative English corpus statistic: deterministic source byte windows, heuristic formatting flags and skewed publisher mix. The paired bootstrap interval is conditional on this sample, not a generalization guarantee. Do not discard 65% of SFT just to simplify the curriculum.
- A full current goal was 39,595 characters long with old GPU2 blockage and old UTF-8 learned-merge advice mixed into a 'READ FIRST' section. This is an instruction-hygiene bug. Archive verbatim and replace **current** goal with a short authoritative cursor; retain original historical receipts separately.
- The old CPU-vs-GPU projection oracle is independent on numerical softmax but shares the same map array and synthetic source distribution. It cannot independently certify map correctness for teacher continuation or stop behavior.
- Existing 70 passing tokenizer tests are mainly structural/unit tests; not actual model benchmark or end-to-end N64 acceptance.

## Decisions awaiting owner (propose, do not enact yet)

**D1 Native student control budget:** Recommended dedicated EOS, BOS, EOT/turn, role boundary and PAD IDs in a NEW 16K student; thinking delimiters remain representable bytes until channel-specific training warrants dedicated IDs. Alternative: require dedicated thinking IDs immediately; either uses a small number of 16K vocabulary slots. Existing source-pinned six student tokenizers stay immutable.

**D2 First expensive compute lane:** Recommended run small **CE-only new-student baseline on GPU2** while bringing one verified post-trained teacher scorer up on GPU1, then matched KD. Alternative: make exact teacher-logit qualification the serial prerequisite and keep GPU2 idle. Both maintain one model per GPU and no GPU0 disruption.

**D3 Research-only offload exception:** Owner previously required **one fully resident 24 GiB GPU for every accepted teacher**. Recommended keep that acceptance standard, and ask separately whether temporary CPU-offload or smaller cross-host scoring may be used as explicitly NON-ACCEPTED debugging if a single-GPU teacher runtime cannot load. Never silently combine GPU1+GPU2.

**D4 Artifact/prereg overhead:** Recommended preserve originals/current write-once through November 30 while allowing future **disposable scratch** with short TTL, a checksum/receipt and first-party source/eval protections, instead of mandatory write-once for every test iteration. Alternative keep all new scratch until November 30.

## Executable next cursor

- **First: student learning baseline, GPU2**: source-pinned English-heavy private TRAIN with held-out validation independent of TRAIN, new student EOS/role policy, small fixed geometry, explicit 2/8/16K checkpointed budget; measure CE and text quality, not only token counts. Exact checkpoint/flags before launch; no teacher translator on N64.
- **In parallel: teacher scorer, GPU1**: audit Mellum GGUF runtime compatibility, full quantized single-GPU residency plus positive headroom, source tokenizer and stop/EOT; get real untruncated logits at a small approved source-only prompt, then conditional BPM/byte-EOT correctness. No CPU-offload for accepted teacher without new owner direction.
- **After:** matched CE+KD with same train/validation/equal compute and raw-byte budgets, monitor repetition, factual/coherence/instruction accuracy, native control tokens and physical N64 committed English tokens and bytes/second.
- **Recovery:** On failure, preserve receipt, release only own exclusive CAS holder in finally, inspect any interrupted PID and queue owner before repair, never reset GPU0/DeepSeek. Paperclip Board must repair SCO-396 original blocked assignee, not create another Lead. Pending owner answers update this file and the existing Mission goal, not a new queue.

## Additional independent data-provenance verification (November 2 Pacific)

Native WRX80 re-hashed the full **1,527,211,589-byte** existing TRAIN-only SFT source (T:\z-scratch\t64q1\external_assistant_filtered_20261013_v1\dialogue.jsonl) using SHA-256, and independently compared it to the original source_manifest_v2.json. **MATCH**: af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e, 27.96 seconds hash wall time. The earlier English SFT sampling report had correctly labelled this full-file hash as *not recomputed in that pass*; that limitation is now separately resolved, without overwriting the original report or data. This verifies file identity, **not** source licenses, PII removal, semantic independence or eligibility of locked evals. Do not require a fresh 1.5 GB hash for every unchanged analysis micro-test; reverify when source content, its manifest or custody changes.

**No GPU lease/process/service mutation was made by this audit.** Retention: this file stays in versioned Git and the mirrored Paperclip SCO-396 document; original immutable research receipts retain their original lifecycle.
