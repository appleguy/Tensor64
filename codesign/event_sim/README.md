# Tensor64 event simulator: panelist front door

Run from **each panelist's own leased worktree** at the same frozen branch commit. Use the shared **read-only** Python 3.15 venv, distinct `--out` directories, and `PYTHONDONTWRITEBYTECODE=1` to suppress Python's incidental bytecode caches. No network, console, commits or shared writable state. **Simulator numbers are SIM, not measurements.** The CLI SHA-256 checks its read-only source calibrations against committed frozen manifests.

```sh
P=/Volumes/NVM/AI_Agent_Runtime/tensor64/eventsim-venv/bin/python
PYTHONDONTWRITEBYTECODE=1 "$P" -m codesign.event_sim.predict --groups 5 --layers-per-group 2 --loops 2 --ffn 1344 --engram-reads 8 --sd-policy hold --pi fast --out /tmp/t64-panelist-a/cdb3
```

**Example outputs (SIM, 2026-10-22 engine):**
- **CDB3 real Engram dense, G5×2×R2 F1344, fast PI:** p5 **822.460 ms/token**, hold/sched **836.201 ms/token**, selected hold **1.196 tok/s**, 16,564,224 B ROM, 7,454,880 B RDRAM. **EXTRAPOLATED fast** until owner scores v3; valid v1 SD held-out agreement ~0.8 ms absolute.
- **A2 CDB3-MoE G5×2×R2, shared F704, E10×F640, top-1, control PI**, explicitly **stand-in Engram SD8**, router deferred in PI waits: `--moe-shared 704 --experts 10 --expert-ffn 640 --top-k 1 --engram-reads 8 --engram-implementation standin --router-placement defer --pi ctrl`; hold **956.385 ms/token**, **1.046 tok/s**, ~65,605,760 B image, **7,924,104 B RDRAM** (stretch tier; strict exceeded). **HELD-OUT-VALIDATED C** for this stand-in, **not** for combined *real* Engram+MoE. Omitting `--engram-implementation standin` correctly returns **ANALYTIC-ONLY** capacity and blank timing.
- **Unbuilt G6×2×R2 F1600, real Engram, fast PI**: `--groups 6 --loops 2 --ffn 1600 --engram-reads 8 --pi fast`; hold **1091.004 ms/token**, **0.917 tok/s**, ~21,699,456 B ROM, 8,139,760 B estimated RDRAM (stretch, not strict), **EXTRAPOLATED** in groups/width. A different `--out` is required for every run.

For a panelist's batch, create a CSV with columns `name,groups,layers_per_group,loops,ffn,moe_shared,experts,expert_ffn,top_k,engram_reads,sd_policy,pi,engram_implementation,router_placement`, then run `"$P" -m codesign.event_sim.predict --shapes proposals.csv --out /tmp/t64-panelist-a/batch`. Single-shape output is `predictions.json`; CSV batches also produce `predictions.csv`. Every metric in JSON carries a value, evidence label and source/reason; each stdout line contains the token interval, tok/s, busy/idle resource costs and capacity margins. `--out` cannot point to the simulator's tracked source/results/frozen trees. Repeated inputs yield deterministic outputs.

**Evidence and limits:** `HELD-OUT-VALIDATED` only inside accepted cases, `EXTRAPOLATED` outside validated group/loop/width/PI, `ANALYTIC-ONLY` for unmodeled MoE (blank ms), `REFUSED` for invalid tile width, current-hidden-state routing (must be ≥1 load ahead), ROM/USB overlap or >8,357,228 B RDRAM. Strict tier **7,597,480 B**, ROM max **64 MiB−128 KiB**, USB reserved **0x3800000..0x38FFFFF**, SD cap **512 MB**. Engram reads must be **0 or 8**.

**Held-out scoreboard (SIM error against MEASURED-PHYS):** A stage scheduling **0.0199 ms/token**; B no-stage SD scheduling **0.0284 ms/token**; C P2G router **0.2809 ms** (**2.13% of delta**) and P3p overlap **0.1079 ms** (PASS 0.25 ms gate); shape g4l3 **2.0% steady / 2.6% hold delta errors**, provisional n=2; fast-PI v1 valid SD **+27.9 ms old miss**, source-state fix reduces paired miss to **~0.3 ms**; v2/v3 new true fast p5 remains unscored at freeze. CPU/RSP concurrent overlap and RDRAM contention feedback are not yet explicitly modeled (increment 9). **Real Engram+MoE, top-2, variable E/Fe timings cannot be claimed.**

Code: `predict.py`; source: `resim.py`, `capacity.py`, `router_extension.py`; acceptance: `test_predict_panelist.py`, frozen JSON/checksums. Every new candidate still requires a ROM build, frozen prediction and strict physical PASS before adoption.
