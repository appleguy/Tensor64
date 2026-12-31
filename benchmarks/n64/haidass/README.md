# Haidass-2.0-146M-Instruct: plain-C reference

A single-token-at-a-time C11 reference of the published
Haidass-2.0-146M-Instruct checkpoint (revision
`860af548450cdbc4d5d7f90325a86b1dad95f53b`), proven to match the
PyTorch model. The N64 version will be built from `haidass.c`.

## Steps

All three steps run on flux. The repo is staged there with
`/Volumes/sNVM/Ops/tools/run-on flux . -- CMD`, or the files can be
piped over ssh.

1. Export the weights:

   ```
   python3 export.py
   ```

   Reads the published `model.safetensors` and writes the flat
   little-endian `haidass-f32.bin` (float32 tensors plus int64 n-gram
   key/row tables) and the generated `weights.h` (tensor name, shape and
   byte offset, per-layer base/kind offsets, revision).

2. Capture golden outputs:

   ```
   python3 golden.py
   ```

   Loads the published model (float32, `use_cache=False`), tokenizes the
   four prompts with `add_special_tokens=False`, generates greedily
   (32 new tokens, stopping after token 36802 or end token 0/36801),
   and writes `golden.json` plus `golden.npz` (full logits and the
   512-dim residual after each of the 31 layers at the last prompt
   token and the first 3 generated tokens) to
   `/mnt/d/t64/haidass-n64-20261230/`.

3. Check the C implementation:

   ```
   python3 check.py
   ```

   Builds `check_main` from `haidass.c`, feeds the prompts from
   `golden.json`, generates greedily, and compares generated tokens,
   logits and per-layer residuals with `golden.npz`. Passes when all
   generated tokens match and the largest logit difference is below
   0.02. Current result: 32/32 tokens matched on all 4 prompts,
   max |logit diff| ~3e-5, no residual layer differing by more than
   1e-2.

## Interface

`haidass.c` exposes `haidass_init`, `haidass_free` and
`int haidass_step(HaidassState *st, int token, float *logits)`, which
processes one token using saved state (KV cache, canon filter history,
last two token ids) and writes the next-token logits. State resets
itself after token 0 (document boundary).

## Per-token state, float32 bytes

Persistent state kept per token in the current document:

| kind | bytes per token |
| --- | --- |
| KV cache, key (31 layers × 512 floats) | 63,488 |
| KV cache, value (31 layers × 512 floats) | 63,488 |
| Canon filter history (31 layers × 2 raw qkv rows × 1536 floats) | 380,928 |
| Layer-0 value for the current token (`v_first`, 512 floats) | 2,048 |
| Previous two token ids (2 × int32) | 8 |
| **Total persistent state** | **509,952** |

Scratch buffers (not persistent) are one hidden vector (512 floats)
for the residual stream plus one qkv buffer (1536 floats) per layer
computation. The KV cache is sized for `MAX_SEQ = 512` in this host
reference; the N64 port will use a shorter window.
