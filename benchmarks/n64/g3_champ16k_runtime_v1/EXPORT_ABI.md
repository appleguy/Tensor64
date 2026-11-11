# G3 exporter interface (work in progress; not yet a trained deployment)

**Implementation update:** the builder has an opt-in trained export mode that
validates and consumes all export sections, including the full external bank.
The trained-format CPU path carries selected softmax gates (commit 25deb3f5).
The synthetic/default path described below still uses its historical routing.
Neither structural validation nor a successful host replay establishes
trainer equivalence; the 16-prompt comparison is still required. References
below to ingestion and trained CPU gating being unimplemented describe the older
synthetic-only build.

Source of truth: frozen `architecture.json` SHA-256 `e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`. All exports must bind the exact checkpoint SHA, architecture SHA, each source/asset SHA and quantization metadata. A SHA binding by itself does **not** prove that rows came from that checkpoint. Do not substitute synthetic weights or prompt-only rows. This describes the current staged consumer interface, not proof that its quantization reproduces the trainer; a trained checkpoint-to-runtime equivalence test is still required.

## Trainer versus deployed activation/KV arithmetic

The trainer's QAT forward fake-quantizes weights but feeds float activations to
linear layers and uses float K/V in attention. The existing C/RSP ABI instead
quantizes each activation vector to signed 13-bit (`amax/8191`), rounds each
GEMV group to Q6, and stores per-token per-head K/V in signed int8. Therefore
identical exported weights do not imply an exact trainer match. In the frozen
16-DEV comparison, input rows match exactly; the first error above 1e-5 is the
first attention activation quantization (up to 7.06e-5 at the sampled positions).
At token zero, where softmax has one entry, int8 V storage alone changes the
attention vector by up to 0.00267. Altering the trainer or only the host oracle
to mask this would not make the guest match. Exact trainer semantics require a
new shared runtime/kernel and KV representation, or a trainer trained with the
runtime's actual activation and KV arithmetic. Neither is established here.
`g3_layer0_trace.py` measures operation boundaries without changing arithmetic;
`g3_cpu_equivalence.py` runs the frozen end-to-end comparison.

## Eight full Engram tables

`--sol11-architecture architecture.json` uses trainer `next_prime`: four **separate full** `[1,179,649,64]` order-2 tables followed by four `[1,966,123,64]` order-3 tables; heads 0,1,2,3 in each order. Do not divide the row count among heads. For each table export one `tableN.rows34` file with exactly rows × 34 bytes in index order. Each row: 32 bytes offset-binary INT4 (code -8..7 stored as code+8; **high nibble is even element**, low nibble odd), followed by the row scale as 2-byte **big-endian IEEE-754 binary16**. Preserve scale bits exactly, including zero and subnormals; do not sanitize. The trained-geometry staged guest and sustained CPU replay use the same exact conversion. Nibble convention differs from the streamed-input row convention below.

The packer `codesign/tools/build_sd_engram_bank.py --sol11-architecture architecture.json --sol11-checkpoint CHECKPOINT --sol11-table table0.rows34 ... --sol11-table table7.rows34 --output BANK` produces table-sequential logical sectors: 15 rows at 34-byte strides, last 2 bytes of each sector zero, final unused slots of each table zero. 78,644 sectors per order-2 head and 131,075 per order-3 head; total 838,876 sectors = 429,504,512 bytes. Manifest records row counts, SHA of checkpoint, architecture, each source and full bank. Logical base 8192 is an ABI coordinate, not permission to write raw card sectors. The runtime maps it through a verified ordered physical file extent list. Eight sector lookups per consumed token, with sentinel 16384 for absent context. Hash is trainer `hash_multipliers(order,head,seed=0)` and `engram_v2_indices` (unsigned 32-bit overflow), modulo that table's actual prime rows; compare against `x5r_row_index`/`x5r_lba`. `verify_packed_bank.py BANK` checks every packed row against all eight source files, including sector/table padding; it does not attest training provenance.

## Streamed input and rank-128 head

* `g3_rows.bin`: 16,384 × 272 = 4,456,448 bytes, token-major. 256 bytes of offset-binary i4 with **low nibble even dimension**, high nibble odd; then eight big-endian 16-bit Q0.15 scales, one per 64-dimensional group. The existing adapter `packed_rows` in `scripts/build_g3_champ16k_runtime_v1.py` demonstrates conversion from the pinned tile format, not a trained exporter.
* `z3_head.bin`: untied A `[128,512]` and B `[16384,128]`, concatenated as A codes 32,768 B, A scales 256 B, B codes 1,048,576 B, B scales 8,192 B; total 1,089,792 B. All are the pinned x5v6 column-group-major 8×64 tile format: `experiments/t64_quality/e2e_decoder_v1/blobfmt.py:pack_tiles` is the executable layout specification (BE 16-bit words and BE Q0.15 tile scales). Runtime performs A GEMV, Q6-to-float, activation requantization, then B GEMV and lowest-index argmax; do not replace it with a tied input table or precomposed dense head without revalidation.
* `engram_kv_fused.bin`: fused K then V projection, `[1024,512]` i4/Q15 tile matrix (262,144 code bytes then 2,048 scale bytes); `engram_norms.bin`: 512 h-norm then 512 k-norm BE float32 values, 4,096 bytes. Exact checkpoint-to-tile quantization and trainer-vs-runtime arithmetic equivalence still need verification.

The builder additionally consumes streamed layer/expert/router matrices, resident norm/step/RoPE arrays and prompt assets through the existing x5v6 format and schedule. Their **trained checkpoint ingestion and complete provenance interface are not yet implemented**: `scripts/build_g3_stream_decoder_v1.py` currently generates synthetic assets. See its manifest and pinned builder for current binary sections; do not mistake `--g3-architecture` for a trained weight exporter. The runtime uses 512 dimensions, 8 query / 2 KV heads × 64, five groups of two physical layers and two loop visits, shared FFN 704, 10 experts of 640 with top-1 previous-token-early routing, and head rank 128 / vocab 16384. Full per-field semantic audit is outstanding. Frozen architecture advertises max sequence 512 while the sustained proof is built with ctx256; ctx512, strict RDRAM fit and a trained-shape physical remeasurement remain unproven. `use_engram=false` refers to legacy Engram while non-null `engram_v2` supplies this model's Engram; confirm against the selected trainer before final export.

**Known semantic blocker:** frozen `moe_top1_raw_gate=true`, `moe_top1_st_gate=false`: trainer `_route` keeps the selected router softmax probability and multiplies expert output by it. Current synthetic guest stores only selected expert IDs and adds the expert down output unscaled (implicit gate 1); synthetic guest/CPU mutual CRC exactness does not establish trainer equivalence. Carry the previous-token selected gate values alongside route IDs and apply them with trainer-compatible semantics before claiming trained deployment. This is not a file-layout issue and is not fixed by this ABI draft.
