# FROZEN — r128 vs r192 untied-head CE preregistration v1 (Lead freeze record)

Frozen by the Tensor64 Lead (agent 158bad31) on SCO-638, from SCO-864. This record and the draft below together form the frozen preregistration. Neither may be edited. Any change needs a new versioned prereg.

- Draft: `PREREG_R128_R192_DRAFT_v1.md`, SHA-256 `dcb59368b10982653b8b40531281ab5ddff78e21fe3c9f49f23f410c969eb9f2` (commit `3f8cf737`). All of §1–§8 stand as written, except where a decision below overrides them.
- Power script: `power_r128_r192_v1.py`, SHA-256 `805244c1e3e7fe90c3c17182e49ab932cb0acf21e25f7be968ddf3d851ed464f`.

## Decisions (draft §9)

| # | Decision | Rationale |
|---|---|---|
| **D1** | **(b)** Freeze the tokenizer to the owner-selected Lightning 16K Global-mass tokenizer, SHA-256 `b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98` (`experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md:13,26`). This overrides draft §1's Tokenizer row. Before any arm is prepared, a 50-update smoke of one arm must exercise this tokenizer's source loader and EOS/PAD rendering in this harness. A smoke failure is a §7.1 abort, not a reason to fall back to Mellum16K. | A rank decision conditional on a non-deployment tokenizer cannot drive the deployment head. The CE16K/KD16K students and the next 16K run (G2-B, SCO-869) use this tokenizer. |
| **D2** | **(b)** The primary EVAL is a fresh admitted panel from P1, with at least 200 documents. The 499-document Stage A panel is reported only as a secondary diagnostic. | Documents are not the binding term (draft §5.5: seed variance dominates by about 180×), so a fresh panel is cheap, and `QUALIFICATION_GATES.md:46` asks for a fresh final check after adaptive use of the Stage A panel (SCO-339). |
| **D3** | Bootstrap resample seed **20261104** is frozen. | Convention, fixed before any result. |
| **D4** | P1 (admitted source-disjoint corpus) needs an owner issue. The SCO-864 lead files it as a Tensor64 Training issue, and it is shared with G2-B (SCO-869), which needs the same fresh EVAL split. | P1 is a hard gate (draft §6). |

## Sequencing (lead ruling; this adds to draft §7)

1. **No GPU arm runs before G2-B's PREREG lands.** G2 failed on format and coherence (SCO-339: 0/20 coherent, repetition 16–20/20), and a head-rank question at δ = 0.010 BPB ranks below that per vision v1 §I-1. If G2-B changes the data mix or the exposure, these arms run on the G2-B recipe, and §1's data and schedule rows are re-pinned in a v2 prereg. Rank stays the only difference between arms.
2. **Variance pilot first.** Run seeds 1996, 1997 and 2027 per arm (descriptive only, per draft §2 item 4), and measure σ_seed. Go to the K = 8 look only if the measured σ_seed is ≤ 0.010 BPB. At K = 8 and 80% power, the detectable δ is (1.96 + 0.84)·σ_seed/√8 ≈ 0.99·σ_seed, so δ = 0.010 needs σ_seed ≤ 0.010. Above that, the outcome is UNRESOLVED and r128 is retained (draft §5.7). Don't scale seeds to chase significance.
3. Gates unchanged: P1 done and the P2 finding (SCO-635 / SCO-825) in hand before any arm; P3 (SCO-340, chain 589→592) passing before any ADOPT is acted on.
4. Every GPU run goes through the 4090 lease (Tensor64 Training gets an idle 4090 first), is noted on its Paperclip issue before launch, and never interrupts the SCO-576 sweep or other live runs.
