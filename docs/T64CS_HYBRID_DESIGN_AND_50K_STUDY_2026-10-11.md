# T64-CS Hybrid: design, hardware budget and 50k persona study

Lane M (Models & Quality). Code: `experiments/t64_quality/t64cs_hybrid.py`,
`experiments/t64_quality/train_t64cs.py`, tests in `test_t64cs_hybrid.py`.

## Current cursor

- **Run:** `T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_20261011` on WRX80, launched 2026-10-11 ~09:05 PDT
  via `T:\z-scratch\t64q1\run_t64cs_50k.cmd` (detached, `wmic process call create`).
  Log: `T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_20261011.log`. ~58k tok/s, 10.9 GB peak, ETA ~11:20 PDT.
- **Queued matched ablations** (`experiments/t64_quality/run_t64cs_ablations.cmd`, waits for
  "Training complete" in the main log, then runs sequentially, same data/steps/seed):
  `t64cs_ablate_noengram_50k_20261011` (85.7M params) and
  `t64cs_ablate_recurrent_only_50k_20261011` (15.48M; no MoE/engram, shared FFN 1408 = 10k-sweep
  Recurrent-4L-Loop3). ~2 h each.
- **Status poll:** `ssh wrx80 "type T:\z-scratch\t64q1\runs\t64cs_hybrid_50k_20261011\progress.json"`.
- **Resume after interruption:** rerun the same `.cmd`; the trainer resumes from `latest.pt`
  (model, optimizer, sampler RNG) unless `--no-resume` is passed.
- **Outputs:** `ckpt_step_{5000..45000}.pt`, `final.pt`, `persona_eval_step_<N>.json`, `progress.jsonl`, `run_meta.json`.

## Architecture

| Component | Placement | Design |
| :--- | :--- | :--- |
| Core | RDRAM resident | 4 pre-norm blocks (GQA 8q/2kv attention + 512-wide shared SwiGLU), looped 3x = 12 steps, additive step embedding |
| Routed experts | SC64 SDRAM, PI-streamed | 32 SwiGLU experts (hidden 384) per physical layer, shared across loops; 12 per-step top-2 routers |
| Router timing | — | Router reads the *pre-attention* residual, so expert DMA overlaps attention + shared FFN of the same step |
| Engram | MicroSD | Hashed bigram + trigram tables, 524,287 slots each, 256 x fp16 = one 512 B sector per read; injected after step 0 via a context-aware scalar gate |
| Head | PI-streamed | Tied 8192 x 512 embedding/LM head |

Closest published designs: MoEUT (Csordas et al., NeurIPS 2024) for shared-layer MoE recurrence;
Pre-gated MoE (Hwang et al., ISCA 2024) for routing ahead of the expert load; DeepSeek Engram
(2026) for hashed n-gram conditional memory. Not yet re-verified against primary sources in this
session.

Engram hash (uint32 wraparound, reproducible in N64 C): with tokens `t[i-2], t[i-1], t[i]` and
sentinel 8192 for missing history,
`h2 = (t[i-1]*0x9E3779B1) ^ (t[i]*0x85EBCA77)`, `h3 = (t[i-2]*0xC2B2AE3D) ^ (t[i-1]*0x27D4EB2F) ^ (t[i]*0x165667B1)`,
slot = `h mod 524287`.

## Hardware budget (`footprint_report`, INT4 8x64 tiles + fp16 scales)

| Quantity | Value | Constraint |
| :--- | ---: | :--- |
| Streamed per token | 9.25 MB (24 experts x 297 KB + 2.11 MB head) | 9.33 MB at 1.5 tok/s, 13.99 MB/s |
| PI time per token | 661 ms -> bus-bound 1.51 tok/s, 99% duty | 1.0-2.0 tok/s target |
| Expert slab | 297 KB | >= 16 KiB |
| Cart SDRAM image | 43.7 MB | 64 MB |
| RDRAM resident weights | 3.6 MB | 8 MB total |
| KV cache, INT8, ctx 256 | 0.79 MB (12 effective layers) | — |
| Expert double buffer | 1.19 MB | — |
| MicroSD engram | 537 MB; 2 reads/token, 1.59 ms uncontended, 5.26 ms worst measured | <= 1% of token budget |
| Params | 354.6M total incl. 268.4M engram; 36.2M active/token | — |

**Not yet validated:** RSP/CPU compute time for ~36M MAC/token (unmeasured for this kernel mix),
RDRAM headroom for runtime/framebuffer/activations (~2.4 MB left after the items above), and
expert-load stalls when routing cannot be issued early enough.

## Training study configuration

50,000 steps x 32 x 256 = 410M tokens. Mixture: FineWeb-Edu 45%, TinyStories 20%, Alpaca
instruct 33%, synthetic persona 2%. AdamW (0.9, 0.95), peak LR 6e-4 cosine to 6e-5, 1k warmup,
wd 0.1 on matrices only, engram tables 5x LR without decay, aux loss 0.01 x (Switch balance +
0.1 x router z-loss), capacity factor 1.5 in training (no drops at inference). bf16 autocast;
INT4 tile QAT from step 37,500. Batch 64 exceeded free VRAM (15.7 GB peak; ~10.4 GB of the 4090 is
held by another tenant) and collapsed to 12.6k tok/s, so batch 32 was kept.

## Persona evaluation protocol v2

- Strict checkpoint loading (fixes the void 1.5/100 result; see the handoff, section 5.2).
- 3 seeded samples per prompt (2 inside training), 96 new tokens, stop at EOS or a new `User:` turn.
- Seen vs held-out split: 7/15 items are covered by the 19-pair synthetic pool
  (mario64, goldeneye, voodoo, sound blaster, floppy-vs-CD, dial-up, solar system).
  **Judge generalization on the held-out score.**
- Corrected 195k dense baseline: overall 38.2, held-out 39.3, seen 37.0.

## Known limitations / next decisions

1. The persona corpus has only 19 unique dialogs; at 2% mixture each is seen ~1,400 times. It sets
   style but cannot teach held-out knowledge. A larger, topic-diverse persona corpus needs LLM
   generation (local Qwen on WRX80 or a subscription model), which requires owner approval.
2. The keyword metric rewards topical vocabulary, not correctness; ~30 points are the diversity floor.
3. 410M tokens is ~6% of the 195k dense model's 6.4B; held-out knowledge prompts are expected to trail
   the dense baseline unless training is extended.
