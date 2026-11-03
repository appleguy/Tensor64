# SCO-414 result report — LFM2.5-8B teacher scoring lane, paused

**State: PAUSED by owner-adjacent disposition, not complete.** All executed work is retained; nothing is
pending execution. This report is the durable answer for the lane as run between 2026-11-02 and
2026-11-03.

## Answer in one paragraph

The lane produced a source-pinned, hash-readback teacher-scoring receipt for LFM2.5-8B posttrained over
the full 660×128,000 Ultra16K layout, including BF16, Q8_0 and Q8_K_XL logprob projections with explicit
residual (teacher EOS/other specials/holes), multi-temperature mass conservation, and occurrence /
compression / source-family / ASCII-whitespace strata. It then established that the **quantisation
branch is not yet qualified**: the retained Q8 split/prefix decode disagrees with the accepted full-layout
reference, while the accepted 660-row full-layout reference replays byte-identically on every re-run. Host
CPU BF16 controls show the eager path is position-consistent (full vs prefix L1 = 0) but differs from the
SDPA path and from the native BF16 graph, so the discrepancy is attributable at minimum to backend
selection rather than to the projection itself. Source inspection of the installed modelling file
identifies four unseparated candidate mechanisms. **No revised Q8 bounds, no canonical likelihood and no
student-quality claim are made.** Prior Q8 branch output remains unaccepted.

## Evidence retained

| Artifact | Where / hash |
| --- | --- |
| Accepted full-layout Q8 reference logits | SHA-256 `9b6064c9ff34c0f3ba40cc7fa687eba4fd8d9aae29fe03cec3802d7bc192dcc9` |
| Partition aggregate (24 rows) | SHA-256 `6e652d0e3257816e747e4bee055ef2e1af5ea103d3f185744ff99db2dc777aef` |
| Original 660-byte mask | SHA-256 `499d4cec57f5b623265bdd87b26cb5d01528e54d1b3d50c51c921b32f242b680` |
| LFM2.5-8B posttrained weights | SHA-256 `c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217` |
| Trained Ultra head (frozen donor/comparator) | SHA `b6f63c50…`; LFM posttrained tokenizer SHA `695be780…` |
| HF CPU backend control receipt | `E:\Tensor64\sco414_c1_hf_backend_20261102_01\UNCLEAN_HF_CPU_BACKEND.json` SHA `656dc5489e066d81ed56c98e5fe9d4272fccb195c76bfc228cd505cacfe7dc74` |
| HF control scorer | SHA `e3666b218f7f4f21faa024feb3026f4cfb6b24f9268261d80253ae823bcb60e5` |
| HF control plan / pre-output addendum | SHA `1170067ff5ff07d4496687f33d0b761db8ad157d046ae0d91ac23ce16bb2dc43` / `4fc05997f5ad1bbcf7c45daa5e959583231a46c5d4159e26bd1f76e5b05f81bf` |
| Installed modelling source snapshot | `sco414/src_snapshot/modeling_lfm2_moe_transformers_5.20.2.py`, SHA `5dc14133903ba7a0f88d82d75e5c1d28d80ed2a686bac40e901232ccda454f33` (transformers 5.20.2 / torch 2.11.0+cu128 / CPython 3.12.9 on WRX80) |
| Source-inspection note (this run) | `sco414/UNCLEAN_c1_hf_backend_source_inspection_20261103.md`; workspace commit `2840556` |
| Scripts, plans, validators | `sco414/` (untracked working directory, preserved on disk) |
| Private C1 rows/aggregates/byte targets | `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/REAL_LFM_POSTTRAINED_BF16_C1_20261101/PROJECTED_C1_258_EVENTS/` |
| Gold-map audit | Tensor64 commit `1ae1ae1b`, `experiments/teacher_transfer_v1/precision_runtime_20261101/c1_goldmap_strata_v1/README.md` |
| Byte-prefix bounds | `experiments/teacher_transfer_v1/precision_runtime_20261101/c1_byteprefix_bounds_v1/` |

## Established results

1. **Full-layout teacher projection (accepted).** 660 source-bounded requests × 128,000-token normalisation,
   BF16 / Q8_0 / Q8_K_XL, teacher-native specials and holes kept in an explicit residual, finite
   normalisation and mass conservation checked at multiple temperatures, strata by source family,
   occurrence and ASCII-whitespace class. Replaying the accepted 660-row reference reproduces it
   byte-identically every time.
2. **Per-target loss retention audit (four arms).** 1996CE, 1996KD, 1997CE and 1997KD scored on the same
   499-document / 655,716-target windows with a frozen position and byte-class audit; the four arms are
   comparable on identical targets rather than on their own aggregates.
3. **Q8 factor diagnostics.** Matched full-prompt vs split decode: median L1 0.023819, maximum 0.233081,
   16/24 rows above 0.001. Suffix-permutation control L1 = 0 (no order dependence in the request text).
   Length ladder and decode-partition controls completed; the full-layout reference stayed byte-identical
   throughout, so the split-decode disagreement is a property of the split path, not of the reference.
4. **C1 gold-map first-hop audit (complete).** 582/606 mapped matches, 24 mismatches (23 teacher-longer,
   1 student-longer), 22/24 whitespace-prefixed, 49 unmatched Ultra IDs carried as explicit residual;
   NumPy cross-check of the mapping arithmetic at 3.74e-13.
5. **HF BF16 CPU controls.** Eager full-vs-prefix L1 = 0 on both cases; SDPA full-vs-prefix L1 =
   0.091853 / 0; eager-vs-SDPA full L1 = 0.269077 / 0.101320; SDPA-full vs retained GPU BF16 L1 =
   0.058650 / 0.106542; HF-eager-full vs native BF16 L1 = 0.256067 / 0.052611. Two deliberately selected
   cases, not a representative sample. The direct prior-vector reference gate remains unperformed because
   earlier HF vectors were not retained.
6. **Source inspection (2026-11-03, read-only).** The installed `modeling_lfm2_moe.py` dispatches attention
   through `ALL_ATTENTION_FUNCTIONS.get_interface(...)` (eager adds a 4-D mask and softmaxes in fp32;
   SDPA is a different body), applies a **separate 2-D boolean mask** to conv layers via
   `apply_mask_to_padding_states`, builds `{"full_attention": create_causal_mask, "conv":
   create_recurrent_attention_mask}`, and its PyTorch `causal_conv1d` fallback does an explicit
   `hidden_states.to(weight.dtype)` → `F.conv1d(padding=k-1, groups=H)` → `.to(hidden_states.dtype)`
   round-trip. Four candidate mechanisms therefore remain unseparated: attention-body choice, SDPA
   length-dependent path, conv BF16 accumulation precision, and per-layer mask-object semantics. No model
   was loaded and no kernel ran in this step.

## What is explicitly not concluded

- The Q8_0 / Q8_K_XL residual ranking is not accepted as the teacher's true quantisation error; the split
  path is quarantined until a retained-vector comparison exists.
- No claim that the HF path is `the` correct definition, nor that the native graph is wrong.
- No canonical-token likelihood statement: gold-map coverage is 582/606 with 49 unmatched Ultra IDs and
  22/24 whitespace-prefixed mismatches.
- No student-quality, CE/KD benefit, clean-data or N64 runtime claim. C1 remains teacher-scoring only; the
  lockbox role was never scored.

## Residual list (unchanged, must travel with any reuse)

178 train / 4 validation HMAC candidates; 297 train / 2 selection lexical candidates; incomplete semantic,
source-family and all-turn certification. Every receipt in this lane is **UNCLEAN** and must be retained
and labelled as such until archive.

## Pause disposition

Paused deliberately so the issue is not re-dispatched while its remaining work is either owner-gated (a
clean, source-family/semantic-disjoint partition; any new irreversible GPU action) or already redirected
into the current program (four ASCII-only 16K student tokenizers, per-teacher adapters, Mellum CE/KD on
SCO-396). Cheapest legitimate reopen sequence if it is resumed: (1) retain full vectors for the SDPA path
and repeat the prior-vector gate; (2) pin `attn_implementation="eager"` with single-thread CPU and f32 conv
to separate attention precision from conv precision; (3) compare the fallback conv against an explicit fp32
`F.conv1d` reference. Nothing above requires a GPU lease.
