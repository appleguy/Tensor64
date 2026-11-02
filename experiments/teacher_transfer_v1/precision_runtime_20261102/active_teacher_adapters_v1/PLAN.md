# Frozen experiment: all active teacher families → native Ultra16K full-head byte-prefix adapters

**2026-11-02, Tensor64 Lane M, SCO-396.** Original teacher tokenizers never modified. This is a deterministic Mac CPU research operation, **NO inference weights or GPU**. Not a newly trained student or permission to use private source texts for student KD.

## Explicit source families (all currently active)

| Family | Original tokenizer SHA256 | Exact pinned HF model revision | Full native model-output width / EOS policy |
| --- | --- | --- | --- |
| Nemotron3.5 Lightning | `623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7` | nvidia / `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` | 131,072 IDs; config EOS2, generation [2,11] |
| Groot-19B / Qwen3.6-35B | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` | Groot `d089dadfe280289b2f3cd2ae9ef9796c2495529a` / Qwen3.6 `995ad96eacd98c81ed38be0c5b274b04031597b0` | 248,320 IDs; generation EOS [248046,248044]; source PAD/assistant-turn distinction |
| Ling-3.0-tiny | `40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60` | inclusionAI / `9a98e35fe1c9ee255f78dd64771c7ae15a799481` | 157,184 IDs; config EOS156895, PAD156892 |

**Substitute source forbidden:** No LFM2.5 nor Qwen3.8 in active scorer experiments. Qwen3.6/Groot share the same BPE ordinary geometry, but have separate checkpoint output distributions and native chat/stop rules.

## Student controls

1. Frozen Ultra `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98` (trained control).
2. Three new **UNTRAINED** student tokenizer candidates from `active_teacher_ascii_v3` private source record, exactly 16,384 IDs, EOS0/PAD1, 256 bases and 16,126 ASCII-only learned merges:
   - NemotronPreTokBPE `367268394f4c50f1854b12a5e24d124724909dbbd09e4e14f91ff1c7e5f37806`.
   - QwenGrootPreTokBPE `d2bc1670110001a525efbe297c7ecde3fe11f361c65ba5e5f3b54de7ee6c4d33`.
   - LingPreTokBPE `a781837a3737953278d2958f44a56d33fc8877eac7ff5e27e1f19f06d53f3891`.
The corpus-only design split was 22,830 ASCII research examples. No student embeddings/head have been trained for these candidate token IDs, so none can be used with existing Ultra weights.

## Native full-output static map and experiment gate

For each native original model output ID in `range(model_output_width)`:
- Source **ordinary ByteLevel token**: decode glyphs to original raw bytes using exact HF/GPT-2 mapping; assign that source ID to the **longest student ordinary token** whose bytes are a prefix of the source token's bytes. Enforce raw-byte equality and preserve first-byte identity.
- Source native special IDs (including configured EOS and any added role/end tokens) and unrecognized/padded output-head IDs: assign to **explicit residual target ID 16384**, never to PAD1 or (by default) EOS0. Record the model's EOS candidate IDs separately. An actual assistant-turn EOS0 mapping requires later task-specific native-chat/stop policy and verification; e.g. Nemo generation EOS2/11 and Groot/Qwen native 248046/248044 must not be collapsed prematurely.
- Native source tokens not inverse-decodable as ByteLevel ordinary glyphs must go to residual with explicit count. Reject any emitted non-ByteLevel source ordinary token in pinned 713 strictly ASCII validation unless it is a native special control.
- Count full source-width partition (ordinary exact/teacher longer/unrecognized, special, orphan), source output IDs to residual, student ordinary IDs with zero first-hop inbound, source pretokenizer/normalizer equality, sample ordinary teacher occurrence and explicit EOS/PAD. Use original tokenizer/sample SHAs; report no corpus text or token IDs. Student-first-hop cannot assert *teacher-generated probability* without **complete native logits**; count-derived residual *ID numbers* are not probability masses.
- Test random synthetic **full source head** softmax (three fixed seeds × T=.5/1/2) and explicit native EOS/PAD/orphan concentration, verifying probability conservation and PAD1=0 with two aggregation implementations. These are numeric controls only, not actual teacher quality.
- Compare each source family against frozen Ultra and three new 16K candidates, but don't choose new tokenizer on mapping counts alone. The new candidates fail promotion gates on source-group Wikipedia; frozen Ultra is trained and preferred.
- Negative tests for source EOS-to-PAD, missing native output IDs, duplicate student byte strings, mismatched original source tokenizer hash, wrong output width, non-byte source token handling, high-byte learned student piece and source license/right scope.
- The 713 original train-role ASCII source panel is **research only**, SHA `d2276d79e0fc6e0222181fec86966e7370c00131e5a572d2222a5f8859b93d00`; no C1 source roles, independent lockbox or model training.

Output a **create-only, private per-family mapping file** (contains 131K/248K/157K IDs) plus a Git-safe aggregate-only source report with hashes. Independent readback must recompute every source model ID map, source special bucket, mass and student normalization. Keep originals through 2026-11-30. No renaming, relabeling or remapping trained Ultra weights.

## Transfer algorithms to compare after static maps

- Sequence CE/SFT re-tokenized by frozen Ultra: exact text, no soft-target event ambiguity; lower fidelity to teacher entropy.
- First-byte event projection and BPM: full teacher softmax → student longest ByteLevel prefix → explicit residual with source EOS handled only after stop-type qualification. **Fast and practical**; not general-case exact when student piece spans multiple native teacher tokens.
- ICLR 2026 Phan/Khisti/Ullrich general-case BPE recursion: exact token likelihood when ordered-subset preconditions hold, general-case exact recursion or bounded approximation otherwise. Our ASCII-pruned/corpus-trained students are *not* original teacher ordered-prefix tokenizers, so **no O(1) shortcut**.
- Experimental TRL GOLD/ULD, AAAI SeDi and ICML E-SCOT: independent span/entropy/transport baselines for low-overlap or heterogenous tokenizers, but no published effect numbers can be presumed for Tensor64. All full-head/KL targets must include omitted probability tail and residual.

**Promotion requires:** real single-24GB-GPU fully resident no-offload teacher, authenticated Paperclip supervisor/CAS lease, model source/role/rights, source EOS/stop semantics, real BF16/quantization correctness, useful source-qualified answer quality, accepted teacher labels/sec and equal-budget student improvement. This CPU map test alone permits **no** model loading, GPU inference, student tokenizer change or source-role promotion.
