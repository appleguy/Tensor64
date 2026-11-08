# Proposed conditional G2-B amendment: general-only stable

**Not yet activated or frozen.** Owner chose option A, conditional on shard 1 not being ready by about Nov 16 (Beads `t-train`, comment by `platform-lead-outside`, 2026-11-08 07:30:56Z). The owner directed the planned stable chat to move into decay and SFT, and directed this be recorded as a PREREG change. This file is a proposal, not activation; do not modify PREREG.md until the fallback is actually taken. The owner will decide seed count separately at readiness.

The original fixed 32×256×16 = 131,072 nominal input slots/update gives 19,465 stable updates = **2,551,316,480 slots**, 3,435 decay updates = **450,232,320 slots**, and 1,280 SFT updates = **167,772,160 slots**. Five percent of nominal stable slots is **127,565,824**. These are *input slots*, not measured valid target positions. Original 5%/22.5% mixes are by sampled valid target positions, and masked user, system, padding, and partial targets make the actual valid denominator data-dependent. Thus 127,565,824 is a nominal planning equivalent, not a measured, exactly transferable count of supervised targets.

| phase | candidate share (valid targets) | nominal input slots | illustrative chat-position equivalent |
|---|---:|---:|---:|
| stable | 0% chat, 100% general | 2,551,316,480 | 0 |
| decay | **61/120 = 50.833333...% chat**, 49.166666...% general | 450,232,320 | **228,868,096** = 101,302,272 original 22.5% nominal equivalent + 127,565,824 moved |
| SFT | 100% chat | 167,772,160 | at most 167,772,160; actual assistant/EOS labels are lower when input is masked |

**Lead decision (continuation 5):** Allocate the moved stable chat to decay: the candidate decay target is 61/120 by valid targets; SFT stays at 100% chat and 1,280 updates. The nominal-slot figures above are illustrative, not exact measured targets. Where supply hits the four-use cap, the PREREG rule reduces chat first and fills the shortfall from admitted general; report realized phase counts. This decision does not activate the conditional fallback.

The following **illustrative scenarios, not realized shares**, assume all nominal input slots are valid targets, the same pool is eligible in each phase, four uses of each label, and greedy exhaustion in decay. Actual masks, record granularity, pairing, phase membership and draw order affect results; actual shares must come from replay accounting.

| Unique admitted labels (hypothetical) | stable chat | decay chat | SFT chat |
|---:|---:|---:|---:|
| 0.25M | 0% | 0.222% | 0% |
| 1M | 0% | 0.888% | 0% |
| 2M | 0% | 1.777% | 0% |
| 5M | 0% | 4.442% | 0% |

Four-use cumulative cap is unchanged. Illustratively, treating all nominal SFT slots as supervised, the proposed decay plus SFT equivalent is 396,640,256 supervised positions and needs at least **99,160,064 unique assistant/EOS positions** at four uses each, ignoring phase eligibility and pairing constraints. The original 20 × 250,000-label target provides only 5,000,000 unique labels / at most 20,000,000 uses, far short of that illustrative requirement. Since SFT targets are masked and sequence packing matters, actual requirements need a manifest- and token-store-based check, not this upper-slot estimate. At branch freeze require a phase-specific capacity check covering cumulative uses, pair eligibility, source admission, and actual label counts; never relax the cap; record chat shortfall and general substitution. P2 general is bounded to four epochs, and stable-only general must not use EVAL or legacy validation data. Unique-label milestone will not be met during a general-only stable phase and remains measured from actual later chat draws.

Factory evidence is not yet a branch-capacity proof: the available `qa-pilot/p2-luna-terra-clean-v1/run-report.json` snapshot (started 2026-11-08 07:34Z) reports 0 drafts, 0 critic accepts and `not_admitted`; its pilot report says native compile and audit were not run. It does not establish how many admitted labels the factory can deliver by Nov 16. Before branch freeze obtain the admitted, screened decay and SFT manifests and their actual token stores; count assistant/EOS labels per record, account for cross-phase record overlap and 50/50 eligible pairs, and compare the resulting per-phase and cumulative four-use capacities with the finally agreed valid-label targets. The general-window cap remains fail-closed; chat exhaustion substitutes general and is not an advance capacity guarantee. This check remains open; do not launch on the illustrative arithmetic.

For the actual frozen P2 store, the eligible-window calculation gives 759,954,488 general target positions (2,969,499 windows). Under the same all-slots-valid hypothetical, the table's four cases project about 4.169, 4.165, 4.160 and 4.144 general epoch-equivalents respectively: each exceeds four. This is a significant capacity risk, **not proof of actual exhaustion**: chat masks mean one chat draw can occupy a full input window while contributing fewer valid labels, and the actual phase-specific inventory and trajectory are unknown. Actual replay enforces each general window's four-use cap and stops on exhaustion; an admitted-record simulation is needed to assess the complete run before launch.
