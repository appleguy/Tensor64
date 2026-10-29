# SCO-142 Lead decision (Tensor64 Lead, 2026-10-29 ~09:15Z) — UNCLEAN, ANALYTIC review, no independent review

**Decision: PARK Mamba2 / hybrid-SSM as a throughput lever for the 256-token looped-MoE-Engram student. Do not queue the GPU screen behind the KD pair now. Keep the research lane open for one cheap CPU-only preflight (below).**

Reconciled against canonical artifacts (`experiments/mamba2_scan_precision_v1`, the 10-24 ARM prereg draft, `2026-10-24_fast_pi_soak_v1.md`):

1. **No state advantage at ctx 256.** Report §2: e=2 N=64 Mamba2 state16 = 128 KiB/layer vs GQA2 KV8 = 64 KiB (KV16 128 KiB); the prereg draft reaches the same conclusion (break-even ctx 128–256). O(1) state only pays above ~512 tokens, which is not the product context.
2. **Mamba2 mixers cost ~2.5x the streamed weight bytes of a GQA2 mixer** (INT4 826 KB vs 328 KB). Replacing 4 of 5 mixers adds ~2 MB/token of weights, and the report's own ledger leaves ~1.2 MB of 8 MiB for Engram, router, expert cache and scales. e=2 hybrids very likely fail the report's phase-0 byte gate before any training.
3. **Report's PI rung is stale-pessimistic.** It costs ten e=2 mixers at 5.3 MB/s (1.56 s). The repo records fast PI (5,4,15,0) at 19.46 MB/s MEASURED-PHYS (soak doc, 2.7 GiB, 0 errors, incl. one cold start; not multi-hour, other units untested). At that rate the same 8.26 MB is ~0.42 s/token — not a 1 tok/s killer by itself, but ~40% of the budget for mixers alone. Production use of the fast setting remains an owner/hardware item.
4. **State precision is the unresolved risk, not a closed one.** Local trained-checkpoint oracle (Mamba2-130M): INT16 state median 0.19% / p99 2.0% / max 9.7% rel-RMS on y; INT8 state 42% median (excluded); 5.2% of head-windows exceed 1%. The report's INT16-state preflight is consistent with this and the NLL threshold is the right test, but nothing shows an RSP kernel or a trained 90M hybrid meets it.
5. **Quality evidence gap stands**: no controlled 50–150M Mamba2+MoE+Engram result at 100–200M tokens; Hymba-class evidence says pure SSM loses exact recall, so only a hybrid is credible.

**Take-forward conditions (any one reopens the screen):** (a) the KD-pair student shows attention/KV or the 256 ctx as the binding quality or memory limit; (b) product context target moves to >=1024; (c) a phase-0 ledger for the **e=1, H=8, N=64** hybrid (429 KB INT4/mixer, 70 KiB state, near byte-parity with GQA2) fits 8 MiB with >=1 MiB reserve and <=0.8 s/token at the 19.46 MB/s rung. Only (c) is cheap: it is a CPU-only ledger update to `sco142/cost_model.py` using the real baseline allocator ledger. Not started.

**Not claimed:** no Tensor64 quality, throughput, clean-data or hardware result; no GPU job was launched or requested; no console use. The report's other cited-paper claims were not re-verified by the Lead. Lockbox untouched.
