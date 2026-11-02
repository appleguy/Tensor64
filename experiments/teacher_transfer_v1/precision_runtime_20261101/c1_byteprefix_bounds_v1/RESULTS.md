# Executed result: real C1 teacher decoded-byte-prefix bounds

**November 2, 2026, WRX80 CPU, HOST / UNCLEAN / C1 SCORING ONLY.** The frozen, pre-outcome plan and implementation were committed as Tensor64 `1c8d934a` before execution. No teacher or student was loaded, no GPU run, no training, no original checkpoint/tokenizer mutation. All 128,000 output classes were normalized, preserving unknown/EOT/special mass.

**What was tested:** exactly the 24 known direct source-LFM gold ID ↔ Ultra gold ID mismatches, plus 48 preregistered lowest-index direct-match controls (8 from each of 6 source families), scored on the original 660-row C1 native BF16/Q8_0/Q8_K_XL full-head distributions. Each output is an event about raw decoded bytes, **not** about the canonical BPE student token.

| Model | 24 mismatches: median conservative lower bound P(next visible bytes start with Ultra gold bytes) | Median original approximate P(Ultra gold *ID*, first-hop) | Median lower minus first-hop | 48 matched controls: median lower minus first-hop |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 | **0.367689** | 0.00005466 | **+0.362701** | +0.00000824 |
| Official Q8_0 | **0.413942** | 0.00007880 | **+0.413891** | +0.00000767 |
| Unsloth Q8_K_XL | **0.361625** | 0.00005033 | **+0.361596** | +0.00000783 |

In **23/24** mismatch examples per model, the teacher gold piece was *longer* than the Ultra gold bytes. In **1/24**, the Ultra gold piece needed teacher continuation. In **22/24**, the selected Ultra gold piece began with a literal ASCII whitespace byte (token-piece flag only). In the 23 teacher-longer examples, a first teacher-native token can already emit a byte stream beginning with the student's gold-piece bytes, even when the deterministic Ultra first-hop *ID* assignment selects another Ultra token. This explains a large *event-definition* gap at those positions and suggests where token-ID-based KD cannot be equated with byte-prefix supervision.

**Interpretation guard (critical):** The 0.36–0.41 medians are *lower bounds on decoded byte-prefix events*, **not** probabilities of the canonical Ultra gold BPE token. The first-hop gold-ID probability and byte-prefix probability are different events; neither is asserted as an estimator of the other. That 23/24 approximate gold IDs lie outside the conservative byte-prefix interval is expected for these different event definitions; it does not prove a numerical normalization fault, teacher error, or KD improvement. Exact student-token event likelihood additionally requires canonical tokenization rules, multi-token teacher continuations and correct within-partial-token conditioning. The 49 first-hop zero-inbound Ultra IDs may still be reachable through multi-token continuations.

**Other safeguards:** Full source hashes were checked against the committed original C1 gold-map audit `1ae1ae1b`; readback verified exactly 72 rows/model, 24 mismatches/model, 48 fixed controls/model, 23 teacher-longer/model, all six source families, strict mass partition, original C1 source role and original BF16/Q8_0/Q8_K_XL identity. Only ordinary teacher pieces participate in the exact next-token visible-byte-prefix lower bound; native specials and unrepresented/hole IDs contribute to the conservative uncertain upper bound, not to a fake student EOS. The first-hop approximate ID mass need not lie inside the byte-prefix event interval.

## Versioned receipts

- Original WRX80 private output directory: `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_C1_BYTE_PREFIX_BOUNDS_20261102_01`.
- `UNCLEAN_C1_BYTE_PREFIX_BOUNDS_AGGREGATE_V1.json`: SHA-256 **`0fa3f0f5eeef3a154c4cb7e0a80b8ece1f1f2b17d9be21ad2fb1cfa85f02f924`**.
- `UNCLEAN_C1_BYTE_PREFIX_BOUNDS_PRIVATE_V1.jsonl`: SHA-256 **`9525ebff49bb58d47b860f926e2151973c228d8df34aa6947676631702e28350`**; 216 private numeric rows (3×72), no raw source text.
- Frozen plan `PLAN.md` SHA-256 `7a41faa6d6997f985bce7c98dfed7ed1bcc6b3788610e6ffa6d9778b70f7d901`.
- Independent, dependency-free `verify_prefix_bounds.py` returned **`PREFIX_BOUNDS_INDEPENDENT_READBACK_OK`**, checking hashes, 216 records, cohorts and source identities, full first-token probability partitions, paired model rows, relationship and quantile recomputations.
- Previous underlying C1 numeric gold audit SHA-256: private 1,980 rows `378cae79ff52da2d5932612ab4b33356d096979a17b8601bf6ed68ec7b4d6e04`; aggregate `1aa63ec2e37ab4ce1db4f784573ccc773adb01b072734f024aeef1caf3b80b34`.

Reproduce only in a **new output version** (write-once current output refuses overwrite) with the source-pinned WRX CPU environment:

`E:\z-build\venv-teacher-bakeoff\Scripts\python.exe N:\AI_Coding_Projects\Tensor64\experiments\teacher_transfer_v1\precision_runtime_20261101\c1_byteprefix_bounds_v1\measure_prefix_bounds.py --out F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_C1_BYTE_PREFIX_BOUNDS_20261102_XX`

**Scientific next test:** A bounded teacher-conditional next-token recursion using accepted original source-qualified inputs, at least the one student-longer case plus a matched sample of the 23 teacher-longer cases. Compare general-case *canonical Ultra token* probabilities with first-hop and byte-prefix event bounds, preserve residual and EOT separately, and use an independent numerical oracle. Require a fresh GPU1 supervision gate if teacher forwards are needed; do not infer multi-hop likelihood or data eligibility from this CPU study. Keep original Ultra tokenizer/head frozen; do not train on C1.

Private artifacts retained through at least November 30, 2026. Corresponding existing Paperclip ownership: SCO-413 adapter research, SCO-414 teacher scoring, SCO-396 Tensor64 Lead.
