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
