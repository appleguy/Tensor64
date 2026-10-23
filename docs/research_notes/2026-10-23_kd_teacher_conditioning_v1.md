# KD teacher conditioning: unchanged weights are not canonical tokenization

MEASURED-CPU, 2026-10-23, t64-codesign. No model weights or inference endpoint used.

The existing `experiments/teacher_transfer_v1/kd_cache_v1.py` constructs teacher input with `Tables.expand`: each student token maps to an exact teacher token or a sequence of teacher pieces. It does not canonically encode the joined text with the teacher tokenizer. This is a defined conditioning method, not a claim that the teacher sees its original tokenizer's sequence.

On the frozen1,920 matched NFC training excerpts, this expansion differs from canonical Qwen3.8 tokenization on **every excerpt for all three student tokenizers**. Expanded IDs decode back to exactly the same UTF8 bytes in every case, with no dropped student positions. Identity expansion through the teacher's own tokenizer exactly matches all1,920 sequences and bytes.

| Input tokenizer | Expanded teacher tokens | Canonical teacher tokens | Exact full-sequence matches |
|---|---:|---:|---:|
| Current8K | 496,465 | 408,683 | 0/1,920 |
| Qwen-derived8K | 494,344 | 408,683 | 0/1,920 |
| Qwen-derived12K | 464,308 | 408,683 | 0/1,920 |
| Teacher identity control | 408,683 | 408,683 | 1,920/1,920 |

Current8K expansion uses about21.5% more teacher tokens on these inputs. Every nonidentity sequence also differs in length; this is not merely a different ID numbering. These are complete training excerpts, not the40 WRX recorded microbatches, not the48 held-out BPB windows, and not a quality measurement. The audit does not directly measure PLE addresses, activations or retained knowledge. Earlier source/hash evidence explains why changed sequences can change learned ngram inputs; it does not quantify the resulting quality effect.

For the replacement Qwen3.8 KD preregistration, separate three choices: teacher weights/checkpoint, canonical versus piecewise-expanded input conditioning, and output probability projection. The historical first-piece full-softmax projection is an approximation with an explicit tail/mass contract. A measurement of its top-k mass under piecewise conditioning cannot by itself qualify the canonical teacher distribution. Do not silently relabel that old measurement or silently change conditioning while claiming the same experiment.

The first unchanged-weight teacher trial should explicitly identify its conditioning method, preserve original raw IDs/hash buffers, and validate byte/position alignment before cache expansion. Canonical-prefix scoring needs exact common boundaries; arbitrary string cuts can retokenize the prefix. The existing Web continuation is producing CPU counterexamples/positive fixtures and checking whether installed numeric-ID probability support can satisfy the projected-mass request. Its first-turn scalar sequence-ranking proposal is a separate mechanism, not an approved replacement for projected-logit KD.

Raw script, aggregate JSON, source/input/tokenizer hashes and visible-run status are Private `working/training_panel/distillation_tokenizer_20261022/conditioning_audit_20261023/`. Visible pane wD:p45, RC0. Diagnostic elapsed5.003s,1,535 document/tokenizer pairs/s; supervised total13.27s includes startup/import/launcher overhead. This small tokenizer/NumPy workload is not a disk-bandwidth or GPU-throughput benchmark. No held-out text was used, no private text copied into Git, and no student/teacher run or adoption followed from this note.

## Canonical boundary coverage and masking

Training lead's first boundary estimate used tokenizers character-offset ends. A followup CPU audit concatenated each token's actual ByteLevel bytes, asserted exact source-byte reconstruction for every document, and matched cumulative byte positions. Character offsets can coincide for different partial-byte tokens within one Unicode character, creating false eligibility. The teacher identity control has100% coverage and no false positives.

| Student tokenizer | Exact byte-aligned ends / student tokens | Coverage | Character-offset false positives |
|---|---:|---:|---:|
| Current8K | 395,273 /484,460 | 81.5904% | 805 |
| Qwen8K | 408,321 /494,344 | 82.5986% | 841 |
| Qwen12K | 408,302 /464,308 | 87.9377% | 722 |

These replace the provisional81.76/82.77/88.09% character-offset estimates for this corpus. No false negatives were found. This is full-excerpt boundary coverage, not eligibility in the actual replay x/y windows: BOS, padding, label masks, prior context and teacher-position indexing must still be validated there. Evidence: same private directory `byte_boundary_audit.py`, `BYTE_BOUNDARY_RESULT.json`, `BYTE_BOUNDARY_RUN_STATUS.json`, `BYTE_BOUNDARY_SHA256SUMS` (3/3PASS); visiblewD:p46/RC0, CPU4.660s.

Canonical teacher conditioning with masked targets is a reasonable primary candidate; piecewise expansion can remain a separate ablation. For lambda=.5 and aligned/valid mask m, the proposed “CE-only elsewhere” semantics require per-labelled-position `(1-lambda*m)*CE_i + lambda*m*KD_i`, averaged over all labelled positions. Existing global `(1-lambda)*mean(CE) + lambda*mean(valid_KD)` has different CE weighting and increases per-aligned-position KD strength as coverage falls. This is a protocol amendment for training to preregister and implement/test, not a change already made here. Preserve the exact historical metric, paired controls and replay; report mask coverage separately from teacher projected mass.

## Output probability support

Web continuation task20261023-025915-1f16 supplied8 passing CPU alignment/echo/projection-collision fixtures and a corrected addendum. Codesign independently confirmed inspected MTPLX `openai.py` equals the installed file: SHA256 `42e602b9bcc7f2d8fdfd711c97202bcc963bfd92e973ef5d0528a375245dc2b9`. Exact actual-token logprob scoring works, but wire top-logprobs use decoded strings, losing numeric teacher-ID collisions. Even exact original-teacher topK numeric IDs alone generally provide only bounds on the aggregated student distribution; many teacher IDs can map to one student ID.

The fresh host feasibility task therefore needs either a reviewed, bounded full-softmax projection diagnostic at aligned canonical positions, or an explicit unqualified mass result. Record projectable mass M separately from conditional projected top32/64 mass and the projected tail; discarded special/unmapped mass1−M is not that tail. The Web first-turn four-candidate ranking loss was corrected as a separate proposal and is not the replacement KD protocol. No live endpoint, package or engine was patched. Training owns the replacement preregistration; host owners own source/resource admission.

## Special-token projection audit

The historical map's implementation does **not** match its comment that specials are dropped. CPU execution of unchanged `build_projection` with the pinned Qwen3.8 tokenizer and current8K student maps248,077 of248,320 teacher rows and excludes only243 padded rows. All21 tokenizer-declared specials are mapped. EOS maps to the identical student EOS; the other20 map to ordinary student token29, `<`. For example teacher `<|im_start|>` and `<|im_end|>` probabilities would contribute to a literal text-token target under this map.

No probability mass or quality was measured in this audit. Thus it does not quantify the harm or permit reinterpretation of the historical0.8B result. It does establish that a retained-mass statistic computed with this map is not “mass after excluding unshared specials.” The replacement protocol should explicitly keep exact shared special identity where intended, exclude other declared teacher specials, and pin that policy/map before measuring M/top32/top64/tail. A backwards-compatible legacy policy may remain for historical or ablation comparisons; no default or old result was changed here. Training and WRX received this finding before any new mass result was available.

Private evidence in `conditioning_audit_20261023/`: `projection_contract_audit.py`, `PROJECTION_CONTRACT_RESULT.json`, `EXISTING_PROJECTION.npy`, run statuses and `PROJECTION_SHA256SUMS` (9/9PASS). Visible successful runwD:p49/RC0, CPU1.010s. First attempt computed the map but failed NumPy-int JSON conversion; the error log/status are preserved. Only output scalar conversion was corrected before the successful repeat. No weights, model inference, endpoint or GPU operation occurred.
