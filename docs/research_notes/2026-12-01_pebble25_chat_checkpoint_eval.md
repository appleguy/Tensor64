# Pebble-25M-Chat (published SFT) evaluated for Tensor64: trained with a double label shift (predicts token t+2)

t64-lead, 2026-12-01. **Evidence class: HOST** (FP32 CPU reference `pebble_ref_sourcealign.PebbleRef`
and the guest C core, mac.local). The official `modeling_pebble.py` needs CUDA `mamba_ssm`, so it
was not run.

## What exists
- `basically-ai/Pebble-25M-Chat` @ `a0ab3a2ea0b8bc1b3fa9ea3bf113ae2f40d5b79e`, Apache-2.0: Pebble-25M
  plus SFT on ~250 M tokens of HuggingFaceTB/smol-smoltalk. `model.safetensors` SHA-256
  `7e3bee3637cdf4e77954d69e05e7d2092d6c1798e06491aa4426924de9c9c2a9` (matches the HF LFS SHA). The
  README chat format is `User: {q}\nAssistant: `, sampled at T 0.7, top-k 50, top-p 0.95, rep 1.2.
  `basically-ai/Pebble-10M-Chat` also exists (not evaluated).
- Same architecture as base. `modeling_pebble.py` and `configuration_pebble.py` are byte-identical
  to base, and config.json differs only in dtype/version metadata. The tokenizer is byte-identical.
  All 68 tensors have the same names, shapes and dtypes; `lm_head` is not stored (tied to `wte`, as the code does).
- Its own model card: chat scores at or near random on several tasks (ARC-Easy 26.68 % vs 25 %
  random, HellaSwag 25.63 % vs 25 %), against base 38.17 % / 27.62 %.

## Measurements
- Packs cleanly: the GPTQ λ=0.01 pack is 18,361,720 B quantized, SHA `7df4ec0d…`. Fidelity to its
  own FP32 is KL 0.01508 bits, 172/192 argmax. So quantization is not the problem.
- **FP32 itself is broken in our reference.** Greedy on `User: Why is the sky blue?\nAssistant: `
  gives "S, they theyue theueueue…". Plain text gives "the of the of the…". The `<|eos|>` BOS and
  trailing-space variants are equally broken. The C core on the GPTQ pack gives character soup.
- Cross-entropy on a fixed 40-token English passage: **base 2.307, chat 5.244**.
  - Swapping a single chat block into base: attention block 3 → 2.686, the other blocks
    2.30–2.43.
  - Swapping a single base block into chat: block 3 → 3.565, the other blocks 4.5–5.2.
  - The damage is spread across blocks and largest in attention block 3.
- Alternative `wqkv` packings in the attention blocks (q/k/v chunk permutations, head-interleaved,
  RoPE half/interleave swaps) are all worse than as-is (5.244 best). It is not a layout mismatch
  we can correct.

## Reading
Under the published code, the published Pebble-25M-Chat weights are a much worse language model than
base, consistent with the card's own near-random benchmarks. The untested alternative is that it
only behaves under CUDA `mamba_ssm`/SDPA kernels. A 2× loss gap from kernel numerics would be
unusual, but a run on a CUDA host would settle it. Superseded by the root cause below; Tensor64 stays on the base checkpoint plus
the sampling decoder, and a chat register needs our own SFT or a verified alternative.

Artifacts: mac.local `~/T64-build/pebble-chat-20261201/` (snapshot, 69-tensor copy, GPTQ codes,
pack, `RESULT_chat_192.json`). `scripts/pebble_gptq_codes.py` and `scripts/pebble_rtn_vs_gptq_192.py`
gained `--sha` for non-base checkpoints.

## Root cause (CUDA, official code, WRX80 GPU 2, owner OK 2026-12-01)
Run on the official `modeling_pebble.py` + `mamba_ssm` 2.3.2.post1 (Triton path, `use_mem_eff_path`
False), CUDA torch 2.14, isolated `--target` dir `~/T64-build/pylib-mamba` (no venv or engine
touched, nothing unloaded, peak 361 MB). The official code **reproduces our CPU reference
exactly**: base CE 2.307, chat 5.244, identical greedy strings, same in bf16. Our configuration is
correct.
- Pebble-10M-Chat fails the same way (CE 6.275 vs its base 2.420).
- Attention variants (RoPE off / interleaved / θ 1e3–1e6, non-causal) do not repair chat (5.21–5.36).
- Chat = base + a small update: median relative weight delta 2.7 %, cosine ≥ 0.99 on every tensor.
- **Target-offset test.** Logits at position i, scored against token i+s:

| model | s=+1 CE / top-1 | s=+2 CE / top-1 |
|---|---|---|
| Pebble-25M base | 2.31 / 0.48–0.56 | 11.9–13.2 / 0.00–0.02 |
| Pebble-25M-Chat | 5.24–6.51 / 0.05–0.06 | **5.06–5.13 / 0.17–0.20** |
| Pebble-10M-Chat | 6.28–6.54 / 0.01–0.03 | **4.56–5.33 / 0.14–0.22** |

Both chat models were fine-tuned to predict the token **after next**. This is the classic SFT
double-shift bug (labels pre-shifted in the collator, then shifted again by the model's loss).
No configuration, prompt format or weight permutation can repair it. The function itself was retrained
toward the wrong objective, and only partially (top-1 ≈ 0.2 at +2).
Scripts: `~/T64-build/pebble_{cuda_check,attn_variants,shift}.py` on wrx80.


## Proof on the SFT data, and repair (owner-approved, 2026-12-01)
**Offset test on smol-smoltalk itself** (train shard, 200 rows, 62,937 assistant tokens, official
CUDA code): base 25M +1 top-1 0.632 / +2 0.019. 25M-Chat +1 0.055 / **+2 0.369**. 10M-Chat +1 0.029 / **+2 0.430**.
On their own training data both chat models predict the token after next. Certain.

**Repair** (`scripts/pebble_chat_repair.py`, wrx80 GPU 2, idle 3090, peak ~3.1 GB, nothing unloaded):
- Start from the published chat weights.
- Single-shift next-token loss on assistant tokens, smol-smoltalk train shard 0, README chat format.
- AdamW lr 3e-4 cosine, bsz 16 × ≤512, 6,103 steps, **31.2 M assistant tokens** (≈ 1/8 of the
  original SFT). About 10 min (25M) / 7 min (10M).
- Held-out smol-smoltalk **test** split, 200 rows, 55,410 assistant tokens:

| model | +1 CE | +1 top-1 | +2 top-1 |
|---|---:|---:|---:|
| Pebble-25M base | 1.570 | 0.636 | 0.019 |
| 25M-Chat published | 5.646 | 0.057 | 0.367 |
| **25M-Chat repaired** | **1.287** | **0.691** | 0.018 |
| Pebble-10M base | 1.783 | 0.601 | 0.019 |
| 10M-Chat published | 7.382 | 0.028 | 0.431 |
| **10M-Chat repaired** | **1.534** | **0.648** | 0.020 |

Repaired weights (wrx80 `~/T64-build/repair-{25M,10M}-chat/`, copies on mac.local
`~/T64-build/pebble-repaired-20261201/`):
- 25M SHA-256 `d28242cb7fba3b9b0a6b36ab8f507d2e0a79b945416905e49e718687a130fb6b`
- 10M SHA-256 `a0811b9adb26a6a4c32f0cc6d8cf1c02675454d1a95875eb8427c1d3ac48bb33`

**Tensor64 pipeline, repaired 25M.**
- GPTQ λ=0.01 pack `b78a4396…`: same 18,361,720 B, so every speed figure is unchanged.
- KL vs its own FP32 0.02145 bits, argmax **184/192**.
- Tile repack passes.

**Repaired 10M.** W8 pack `a8e1a2b8…`.

**Samples (HOST, guest C core, deterministic sampler k 40 / T 0.7 / rep 1.3, ≤64 tokens).**
- The published chat models emit character soup, for example "They light col, aic-,oit,itl are thear
  lest ande,ifing it be".
- The repaired models write fluent chat-styled English, for example 25M on *three tips for staying
  focused*: "**Start by focusing on the key areas of your study, which can be challenging or
  impossible to attain without breaking down your essential subjects (e.g., reading, writing).
  Studying is another crucial step…"
- At this size the content often drifts, and some answers turn into code blocks (smol-smoltalk
  style).

Not done: a judged coherence score for the repaired models, and a ROM build with chat prompts.

## Physical run on the SC64 (2026-12-03, step 4b; ROM build with chat prompts — the missing item)
tensor64-signal (sabi xhigh lane) → continued as ds4 after the 11:50 PM lane move. ROM
`6004b7f814650e5cdf09da75cc2915f41a05e8f0e329ca8f72b260e0584546f9` = canonical default chat25
build (`pebble25_visit.z64`, rebuilt 2026-12-01 from main `7a6a34210`; the `pebble25_demo.z64`
beside it was the ares twin `e5c59640…`, so the canonical ROM was staged from the visit file).
Greedy: `PEBBLE_DECODE,sampling=0,top_k=40,temp_q8=179,rep_q8=333,rep_window=64,seed=0x54363434`.
8 chat prompts, gen 48/prompt, ROM wall-clock budget 900 s (`PEBBLE_BUDGET_SECONDS`).
- **Completed: `PEBBLE_DONE`, 110 tokens** (2 prompts × 48 + 14), `budget=exhausted` at the
  900 s cap (session 1,483 s incl. init). `ms_per_token=8238.913, pi_ms_per_token=1065.188,
  pi_bytes=2019844200` (18.36 MB/token @ 16.44 MB/s). Same code as PR1, so same CPU-bound
  wall as the ledger caveat predicts.
- Verbatim answers as printed (generated text after the 48-token cap; the mid-word endings are
  the token cap, not a text-buffer cut):
  - `User: What is the Nintendo 64? Assistant: ```pythonimport redef Nintendo_64(): """ Returns a Nintendo 64 Nintendo 64. R`
  - `User: Why is the sky blue? Assistant: ```The sky blue is blue, and the sky blue is white. The sky blue is blue, and the sky blue is white. The sky blue is bl`
  - `User: Give me three tips for staying focused while studying. Assistant: **Stay focused**: Stay focused on your go` (14 tokens, budget exhausted)
- Reading: first physical chat-tuned Pebble output on the console. It shows the documented
  repaired-25M behaviour — chat-styled markdown (`**Stay focused**`), smol-smoltalk code-block
  drift, and repetition — i.e. a real chat register but not a usable assistant at this size.
  Matches the HOST/GPTQ-coded-core samples above; no new checkpoint finding.
- Evidence: mac.local `/private/tmp/pebble-run/evidence/pc1-20261203-214305/` (run_receipt.json,
  guest_usb.log) + screenshots `screenshot-2612032143*` (BOOT), `…214922` (GEN 1/8),
  `…220748` (final).
