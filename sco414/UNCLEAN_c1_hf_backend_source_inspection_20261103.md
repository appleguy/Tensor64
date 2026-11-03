# UNCLEAN — SCO-414 host-side source inspection of HF Lfm2Moe attention/mask/conv paths

Status: **source reading only**. No model was loaded, no GPU lease taken, no kernel executed in this
step. This note exists to preserve the reasoning behind the retained HF CPU control results and to
name candidate mechanisms for the eager-vs-SDPA and HF-vs-native BF16 divergence. It does **not**
isolate a cause and does not validate or invalidate the Q8 branch output.

## Provenance

| Item | Value |
| --- | --- |
| Host | WRX80 (Windows), `ssh wrx80` alias, verified |
| File read | `E:\z-build\venv-teacher-bakeoff\Lib\site-packages\transformers\models\lfm2_moe\modeling_lfm2_moe.py` |
| File size / SHA-256 | 30,231 bytes / `5dc14133903ba7a0f88d82d75e5c1d28d80ed2a686bac40e901232ccda454f33` |
| Runtime reported by venv | transformers 5.20.2, torch 2.11.0+cu128, CPython 3.12.9 (MSC v.1942 64-bit) |
| Preserved snapshot | `sco414/src_snapshot/modeling_lfm2_moe_transformers_5.20.2.py` (same SHA-256, re-verified after copy; upstream Apache-2.0 code, retained for audit only) |
| Model class | `Lfm2MoeForCausalLM` (per retained HF control receipt) |

## Lines that matter (quoted from the hashed file)

- **261–283 `eager_attention_forward`**: `attn_weights = QKᵀ*scaling`; if a mask is present it is
  **added** (`attn_weights + attention_mask`), then `softmax(..., dtype=torch.float32)`, then
  `.to(query.dtype)`, then `P·V`. Eager therefore consumes a 4-D additive mask and accumulates the
  softmax in fp32.
- **326–328 dispatch**: `ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,
  eager_attention_forward)`. So `attn_implementation` selects an entirely different attention body;
  eager and SDPA share only the projections, RoPE and output projection.
- **345–354 `apply_mask_to_padding_states`**: conv layers multiply the hidden states by a **2-D
  boolean** mask (`hidden_states * attention_mask[:, :, None]`, cast back to the input dtype). This is
  a different mask object and different semantics than the 4-D additive mask given to attention
  layers.
- **357–397 `causal_conv1d_fn` / `causal_conv1d_update` fallbacks** (used when the `causal_conv1d`
  hub kernel is absent — the retained receipt reports the PyTorch fallback was used):
  - `causal_conv1d_fn` does `F.conv1d(hidden_states.to(weight.dtype), …, padding=k-1, groups=H)[:, :, :seq_len]`,
    i.e. symmetric padding followed by truncation, then `.to(hidden_states.dtype)`.
  - There is a **dtype round-trip**: `hidden_states → weight.dtype` inside the conv, result cast back
    to `hidden_states.dtype`. In BF16 this means the convolution arithmetic and its accumulation
    precision are whatever CPU `F.conv1d`/oneDNN chooses for BF16, not an explicitly fp32 accumulation.
  - `causal_conv1d_update` concatenates the rolling state buffer, runs `padding=0` conv, slices
    `-seq_len`, and mutates `conv_state` in place via `copy_`.
- **400–466 `Lfm2MoeShortConv.forward`**: two distinct code paths —
  single-token cached decode (`seq_len == 1` and a previous state and not `record_past`) takes
  `causal_conv1d_update` with an in-place state copy; any other shape takes
  `update_conv_state` + `causal_conv1d_fn` and then slices `[:, :, -seq_len:]`.
- **574–615 layer-type mask mapping**: if `attention_mask` is not already a dict, the model builds
  `{"full_attention": create_causal_mask(...), "conv": create_recurrent_attention_mask(...)}` and each
  decoder layer receives `causal_mask_mapping[self.config.layer_types[i]]`. A caller that passes a
  precomputed dict, or a bare 2-D tensor, therefore reaches different mask objects than the default
  path, and attention layers and conv layers are masked by **different utilities by design**.

## Reading of the retained control numbers (unchanged data, no new run)

Retained HF CPU control (SHA `656dc548…fd74`): eager full-vs-prefix L1 = 0 on both cases; SDPA
full-vs-prefix L1 = 0.091853 / 0; eager-vs-SDPA full L1 = 0.269077 / 0.101320; SDPA-full vs retained
GPU BF16 L1 = 0.058650 / 0.106542; HF-eager-full vs native BF16 L1 = 0.256067 / 0.052611.

Consistent candidate mechanisms, all **unseparated**:

1. **Different attention bodies.** Eager (fp32 softmax over an additive 4-D mask) and SDPA (host CPU
   kernel selection, mask dtype/`is_causal` handling) are not the same computation. A ~0.1–0.27 L1
   shift over a 128K-way distribution is compatible with a different CPU SDPA kernel plus 128K-class
   long-tail mass movement; magnitude alone does not identify a bug.
2. **Length-dependent SDPA path selection.** SDPA full and SDPA prefix disagree (0.091853) while
   eager full/prefix agree exactly (0), which points at sequence-length-dependent kernel or mask
   materialisation inside the SDPA path rather than at the shared projections/RoPE.
3. **Conv-layer BF16 precision.** The fallback conv round-trips dtypes and relies on CPU BF16
   `F.conv1d` accumulation, whereas a native f32-accumulating short-conv graph would not reproduce
   those roundings. This is a plausible contributor to HF-vs-native BF16 divergence even when the
   attention path is identical.
4. **Mask-object semantics.** Conv layers consume a 2-D boolean mask; attention layers consume a 4-D
   additive mask; the model constructs them from different utilities. Any scorer-side shortcut
   (passing one tensor for both, or a precomputed dict) changes what each layer actually sees.

**Not established:** which of (1)–(4) dominates, whether the HF path or the native path is closer to the
canonical model definition, and whether the prior Q8 prefix/branch output is correct. The prior Q8
branch output therefore remains **unaccepted**. `seq_idx` is accepted by the fallback signature and
ignored by the fallback body, so batched/packed-sequence use is also not covered by these controls.

## Disposition

- Cheapest legitimate next isolates, in order, if this lane is reopened:
  1. Same-case, same-seed vector capture for the SDPA path (prior HF vectors were not retained, so the
     direct prior-vector reference gate is still unperformed).
  2. Force `attn_implementation="eager"` and `torch.backends`-pinned CPU single-thread for both full
     and prefix, keeping conv in f32, to separate attention-precision from conv-precision.
  3. Compare the fallback conv against an explicit fp32 `F.conv1d` reference on the same activations.
- No revised Q8 bounds, no kernel acceptance claim, no student-quality claim follows from this note.

## Residual list (must travel with any reuse)

178 train / 4 validation HMAC candidates, 297 train / 2 selection lexical candidates, and incomplete
semantic, source-family and all-turn certification. C1 is teacher-scoring only; lockbox role never
scored. All results here are **UNCLEAN** and cannot support clean-data, canonical-token likelihood or
student-quality statements.
