# Arm pre-registration DRAFT: Mamba2/SSM hybrid trunk vs the compact transformer trunk (t64-codesign, 2026-10-24 PDT) - NOT FROZEN, no GPU run authorized

Owner words (12:47 PM): "Should we use Mamba2 or any other architecture?"; selector 1:0x PM: "Instruction mix in late pretraining (Recommended), Mamba2/SSM hybrid arm". Design and CPU work only until a GPU is admitted and the owner lifts the distillation pause (CE-only was authorized by the 12:4x selector, A49; this arm is CE-only, no teacher, no KD).
Reuses the Q16 compact-trunk harness (`2026-10-24_q16_trial_prereg_freeze_packet_v1.md`, packet 74dd44e8): seeds 1996/1997, original-byte exposure with the 20/80/200 M cumulative checkpoints and the pre-declared 800 M extension, exact-once scorer (heldout candidate SHA a151d87a..., plan SHA c1256290..., policy `Q16_BPB_256_CHUNK_RESET_EOS0_BOS_NO_EOS_TARGET_v1`), paired bootstrap by document (10,000 draws, fixed seed, strata kept), tokenizer/head of the Q16 stage-1 winner (A2 dense tied 16K if this runs first), identical optimizer/LR family, QAT mode and bytes per update across arms. Labels: HOST = repo fact, ANALYTIC = arithmetic, PLAN = documented but unmeasured, UNKNOWN = no number exists. Published-literature claims are absent on purpose: they arrive with d02 (`arms_evidence_v1.md`) as a dated amendment, with sub-200M evidence separated from large-model evidence.

## Question and what each outcome falsifies
At equal bytes, equal non-embedding parameters (+-3%) and equal head, does replacing some attention mixers with Mamba2 mixers change BPB, and what would it cost on the N64? Falsified for the 256-context harness if the pure and hybrid SSM arms are worse than T0 by more than the non-inferiority margin: then SSM has no reason to enter before long-context memory (KV) is the binding constraint. Because the harness context is 256, this draft **cannot test the SSM's main advantage** (constant state vs a growing KV cache): a non-inferior result here only licenses a second, separately pre-registered stage at ctx 1,024 (HOST: the T64CS doc ranks SSM layers 4th of 5 long-context options, behind cross-loop KV sharing, MQA and sliding-window attention, `T64CS_HYBRID_DESIGN_AND_50K_STUDY_2026-10-11.md` "Critical review").

## HOST facts the design rests on
- `experiments/t64_quality/t64cs_hybrid.py` has **no SSM block** (`rg -i 'mamba|ssm|recurrent'` finds nothing in that file; the "recurrent-only" ablation in the 10-11 study is loop recurrence, not an SSM). New default-off trunk option required, byte-identical state_dict/forward/loss when off (repo convention; same rule as the Q16 trainer-support task).
- Frozen trunk: d_model 512, 8 heads x head_dim 64, kv 2, ctx 256, 5 physical layers, shared FFN 1536, 15,081,472 non-embedding non-head parameters.
- Falcon-H1-90M (a Mamba2 hybrid) ran on the console path: decode was PI-bound (about 49.8 MB/token at 5.23 MB/s PI, DMA wait 6.6 s of about 10 s per token at ctx ~2), `sd_mamba_step` was about 1.2 M state updates per token (24 layers x 24 heads x 32 p x 64 n) at about 75 VR4300 cycles each, state bf16 in RDRAM 2.36 MB (`HANDOFF_FALCON_RSP_SCAN_2026-10-03.md`). An RSP fixed-point Mamba2 scan overlay was then built (`benchmarks/n64/rsp/rsp_mamba_scan.S`, `mamba_scan.c`, commits 97d7de0e and 7e64d4ba) and a 24-token Falcon run with int16 state completed in Ares at 3.1 s/token (`benchmarks/n64/results/ares-mac-falcon-sc64-mamba-int16-full24-2026-10-03.log`). That is **emulator (Ares) behaviour on a different model, not a physical or Tick number**.
- Tick has no scan/recurrence stage (`rg -i 'mamba|ssm|scan' codesign/event_sim` finds only an unrelated comment), so every SSM cost below is UNKNOWN to Tick until a scan stage is added and calibrated.
- WRX80 is Windows-native; the cursor GOTCHAS record that Mamba/conv CUDA kernels are absent on the Windows route (the community claim "Windows lacks Mamba kernels" is not established for CUDA). Training feasibility therefore needs either the kernels or a pure-PyTorch chunked scan; throughput of that fallback is UNKNOWN (15 M-parameter trunk at ctx 256 is small, so slow-but-feasible is HYPOTHESIS).

## Arms (4 core; each seed 1996 and 1997 from the start)
| arm | mixers per layer (layers 1..5) | purpose |
|---|---|---|
| T0 (control) | A A A A A (today's compact transformer trunk, the Q16 A2/winner arm) | reference; same run as the Q16 head-screen arm if the recipe and exposure match, else retrained |
| H3 | S A S A S (3 Mamba2, 2 attention; attention at layers 2 and 5) | hybrid: attention retained for exact recall |
| H5 | S S S S S (pure Mamba2) | tests whether any attention is needed at ctx 256 |
| H1 | S S A S S (1 attention, middle layer) | cheap hybrid; sits between H3 and H5 |
Layer positions are declared now, not tuned (a position sweep would be a multiple-comparison fishing trip). FFN stays 1536 in every layer. Parameter matching: the attention mixer is 655,360 parameters per layer (ANALYTIC: q and o 512x512, k and v 512x128 each); a Mamba2 mixer at d_inner 512, state N 64, head dim 64, 1 group is in_proj 512 x (512 + 512 + 64 + 64 + 8) = 593,920 plus out_proj 262,144 plus a small conv, about 0.86 M, i.e. +0.2 M per swapped layer. Freeze-time item (t64-training): set expand/N (or the FFN hidden) so total non-embedding parameters match T0 within +-3%; the matched numbers go in the manifest, and unequal parameters are reported, never hidden. If a matched Mamba2 config cannot be built the arm is INCONCLUSIVE, not "run at +30%".
Equal-FLOPs vs equal-parameters: report both parameters and a forward-FLOP count per arm; the gate uses equal bytes and equal parameters (+-3%); FLOP differences are reported, not matched.

## Metrics and gates (upper paired 95% CI of arm minus T0; straddle = INCONCLUSIVE; no favourable seed)
- Primary: overall BPB on the exact-once scorer at the 200 M-byte checkpoint (cumulative checkpoints at 20 and 80 M reported; shape of the curve, not only the end point).
- Non-inferiority: H3/H1/H5 vs T0 upper CI <= +0.010 BPB overall and <= +0.015 on the assistant and factual strata (same tolerances as the head screen; predeclared, not power-justified; d08 may change them before freeze). Superiority is reported if the upper CI < -0.010, but no decision follows from superiority alone at ctx 256.
- Task metrics (Q16 set): four-choice knowledge and instruction following each regress <= 2.0 points; floor effects likely at this size, so state the P0-style floor next to them.
- Quantisation: the FP-to-INT4/QAT penalty gate (<= +0.015 BPB) is run **per arm** and is the first N64-relevant gate for SSMs: the scan state and the dt/B/C projections are plausibly more quantisation-sensitive than attention weights, but I have no measurement or cited source here (HYPOTHESIS, to be measured; Falcon's int16 state worked in Ares for one 24-token prompt, which is not a quantisation study).
- Stability guards: non-finite loss, state or dt overflow, loss-curve divergence between seeds larger than the arm difference (report, do not drop a seed).

## N64 reading (repo evidence only; every cell labelled)
| quantity | transformer T0 | Mamba2 (example d_inner 512, N 64, head dim 64) | label |
|---|---|---|---|
| per-layer mixer weights streamed | 655,360 params | about 856,000 params (+31%) before matching | ANALYTIC; matched at freeze |
| recurrent state per layer | none (KV: 256 B/token/layer at INT8) | 512 x 64 = 32,768 values (32 KB INT8, 64 KB bf16) | ANALYTIC |
| memory at ctx 256, 5 layers | KV 327,680 B (320 KiB) | 160 KiB (INT8) to 320 KiB (bf16) | ANALYTIC: no memory win at ctx 256; break-even per layer is 128 (INT8 state) to 256 (bf16 state) tokens, so the advantage starts above ctx ~256-512 |
| scan state updates per token | n/a (attention over <=256 positions) | 32,768 per layer, 163,840 for 5 layers | ANALYTIC |
| CPU cost if the Falcon C path were reused | n/a | 163,840 x 75 cycles / 93.75 MHz = 0.13 s per token (cross-check: Falcon's 1.18 M updates x 75 cycles = 0.94 s vs its 0.96 s profile counter) | ANALYTIC scaling of a Falcon cycle figure; NOT valid for this model |
| RSP scan overlay | n/a | built, Ares-run on Falcon only; no physical stopwatch, no Tick stage | UNKNOWN for this trunk |
| PI streaming per token | weights x bytes/weight | dominated by the same weight bytes; the mixer swap changes bytes by the matched-parameter delta (target 0 +-3%) | ANALYTIC |
Consequence: at ctx 256 the SSM's N64 case rests on cost per token, and its cost is UNKNOWN to Tick; before any claim the sequence is (1) quality arm passes non-inferiority and the per-arm INT4 gate, (2) a Tick scan stage is added from a physical RSP-scan stopwatch (hardware-lane ticket; I run no console job for this draft), (3) only then a ctx-1,024 stage where KV (1.25 MiB for 5 layers at INT8, ANALYTIC 256 B x 1,024 x 5) competes with state for RDRAM (the T64CS study counted about 2.4 MB free, for a different 12-effective-layer model).

## Dependencies (new work flagged; I write none of it)
1. Q16 stage 0 deliverables and admission, unchanged owners (t64-training, wrx-lead); owner lifts the pause.
2. New for this arm (t64-training): Mamba2 mixer in `t64cs_hybrid.py` behind a default-off option with the byte-identical-when-off test, a per-layer mixer-type tuple, QAT coverage for in/out projections (state and dt handling stated explicitly), and a decision on kernels vs pure-PyTorch scan on WRX Windows (GPU kernel availability unproven).
3. Parameter-matched configs and the 800 M extension rule carried over from the Q16 packet.

## Cost and stop rules
ANALYTIC only: 4 arms x 2 seeds x 200 M bytes is the Q16 head-screen order (about 1-4 GPU-hours) if the SSM scan trains at transformer-like speed; a pure-PyTorch scan could be several times slower (UNKNOWN), so the 6 GPU-hour per arm-seed stop rule is the binding limit. Stop rules as in the Q16 packet: non-finite loss, scorer-parity or disjointness failure, VRAM above the admitted share, free disk below 40 GiB, or 6 GPU-hours on one arm-seed: stop, keep complete checkpoints, report INCONCLUSIVE; a crashed arm is rerun once, a second failure is a finding.

## Unfrozen; freeze rule
Becomes a pre-registration only when Q16 stage 0 exists, t64-training accepts the trunk work and kernel route, the owner lifts the pause, wrx-lead admits a GPU, and I add the hashes and freeze record. Amend with d02 (published sub-200M SSM results, INT4 behaviour) and d08 (power) as a dated section before the freeze; no gate edits after the freeze record.
