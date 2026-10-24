# GPU use queue audit: what I would restack if built fresh (t64-codesign, 2026-10-24 ~14:0x PDT)

Owner ask (~2:0x PM): "Audit the GPU use queue, is there anything to restack if you built it fresh based on best current knowledge?"
Scope and limits: READ-ONLY, from Mac-side records only (no WRX access, per my goal). State is as of t64-training's cursor LIVE block (E_dense progress stamped 13:21), not a live look; wrx-lead owns admission and order, so everything below is a recommendation. Labels: HOST = repo fact, ANALYTIC = arithmetic, UNVERIFIED = taken from another agent's cursor.

## Queue as recorded (UNVERIFIED, `2026-10-13_principal_architect_cursor.md` LIVE block)
| device | now | then |
|---|---|---|
| WRX GPU0 (4090) | H6 E_dense step 2,450/22,888 at 13:21, 196k tok/s, ETA ~17:10 (ckpt every 5,000 steps = about 56 min apart, ANALYTIC) | N3B pair |
| WRX GPU1 (4090) | h6_e_moe rescore | S1b noise-floor repeat (B', F'), then Q16 LR check A2 x3 (200 M bytes each, batch 124x256, 1,529 steps), A0' x3 after the 8K twin export |
| WRX GPU2 (3090) | GLM loaded, recorded idle (same cursor, FINDING line: "never offered") | none |
| Paused by owner (11:55) | 35B teacher cache (stopped at chunk 003), Nemotron smoke, KD-35B arms | resume only on the owner's words |
| Cloud | 0 pods; account billing $7.5380 of $40 (driver log said $1.6645) | none |
| Mac | mac-lead Qwen window 7 (~2 h, MLX, not GPU) | jobs 141/143 resume |

## What I would change
1. **Schedule the teacher residency receipts; they have no slot.** The v3 freeze needs them (`teacher_v2_v3_reconciliation_v1.md` row 3: "0 of 5 qualify today") and none is in any GPU's list above. They need exclusive VRAM (35B-A3B Q4_K_M is 21.15 GB with 1.5 GB spare), so they cannot share a 4090 with training. Put them on GPU1 right after the Q16 LR runs, before any cache.
2. **Shrink that block from 5 to about 3.** LFM2.5-8B-A1B drops out (no tokenizer file anywhere: disqualified on the tokenizer axis, owner 1:1x PM "that is fine"; reversible only by an owner-approved tokenizer-only fetch). OLMo-Hybrid-7B has no local weights or tokenizer in my notes (proxy only): hold for an owner-approved fetch. Nemotron: Q4_K_M is 25.4 GB and does not fit; IQ4_NL is untried and WRX Windows Mamba kernels are unproven, so expect "disqualified on residency" after at most one cheap attempt. That leaves Qwen3.5-35B-A3B-Base (needs the 8K and 16K logits-path run), Gemma-4-26B-A4B **Base** (the measured GGUF was labelled Instruct; Q5/Q6 untried), and Nemotron.
3. **Do not resume any teacher cache before the tokenizer is decided.** HOST: `experiments/teacher_transfer_v1/t64_cache_hf.py` writes top-32 after a many-to-one scatter into the **8,192 student bins** through the P1 map, at the student's logit rows. An 8K cache cannot serve the owner's chosen design target (Qwen-mix 16K, selector A34: Qwen boundary coverage 81.6% at 8K vs 90.8% at 16K, my tokenizer note 2ac46e2b). The 35B cache is about 5.8 GPU-hours (ledger, wrx-lead GO 11:35) and would have to be rebuilt if 16K wins. Sequence: Q16 stage 1 picks head/tokenizer, then one cache. Unchecked: whether the stored chunks also keep raw teacher top-k that could be re-projected.
4. **Order GPU1 by downstream unblock per GPU-minute.** Q16 LR x3 first: ANALYTIC cost is minutes to well under an hour each (Q16 freeze packet budget), and it gates 8 stage-1 runs and the head decision. S1b next, with a deadline: its verdict decides the throughput flag for the N3B pair when GPU0 chains at ~17:10 (the S1 tok/s ratio was 1.2116, so a PASS is worth about 21% on every MoE run). The E_moe rescore can slide behind both unless already running: the H6 rule needs E_dense to finish (~17:10) anyway.
5. **One declared chain per GPU instead of mail-gated steps.** GPU1 sat idle roughly 07:10-09:3x last night (same cursor, FINDING line) because each step waited on a mail. A queue manifest with dependencies, stop rules and auto-mailed receipts (GPU0 already auto-chains) is the fresh-build version. wrx-lead's design call.
6. **Offer the 3090 for the whole Q16 comparison family, or none of it.** The compact trunk (15.08 M non-embedding parameters) is far smaller than the E_moe runs (peak 7.31 GB); running LR and stage 1 on the 3090 beside GLM would free GPU1 for residency work, if GLM leaves the spare memory (wrx-lead and GLM safety first; owner 10-23 15:5x allowed trying small models there). Hard rule either way: one comparison family = one device class + one software stack. The cloud pods already showed cross-host numerics failing (R3), and the paired-CI gates assume it. Never A2 on a 4090 and A0' on the 3090.
7. **My own arms go behind Q16 stage 1 on the same device** (instruction-mix and Mamba2 drafts, commit 3d5b78d6): ANALYTIC 1-4 GPU-hours per family. Mamba2 first needs a ~20-minute throughput probe of a pure-PyTorch scan on the WRX Windows route (kernels unproven) before its budget is believable.

## What I would not change
- GPU0 H6 E_dense then N3B: the owner's 11:55 message says to focus on model research; pausing at a 5,000-step checkpoint would cost up to about 56 minutes of recompute (ANALYTIC), and nothing queued is short enough to be worth it.
- Paused lanes stay paused (35B cache, Nemotron smoke, KD-35B arms) and cloud stays at 0 pods (pod training was never run; the Q16 arms do not need cloud).
- Q16 CE-only stages 0, 0.5 and 1 stay unpaused (selector 12:46).

## To verify before anyone acts
Live E_dense step and whether the rescore has started; GPU2's real state (GLM loaded or not, free VRAM); N3B pair size (not in the cursor lines I read); whether the 35B chunks keep raw top-k.
