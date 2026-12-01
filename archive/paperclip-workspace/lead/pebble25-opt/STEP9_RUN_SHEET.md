# STEP 9 RUN SHEET — physical PI stream measurement of the adopted 25M pack

Bead: created for this task. Executor: **n64-console**. Owner of interpretation and any ledger
restatement: **tensor64-lead**. Lease: granted by lead on owner-delegated authority
(message `gc-wisp-o112gs`): *one read-only PI stream measurement on the 25M pack, no other console
work in the window, normal SC64 exclusive admission, no GPU.* Written before starting, per that
grant. Prior approval of this sheet is not required.

## 1. Corrected premise — read this first

PLAN-25M-OPTIMIZATION step 9 says: *"Physical PI measurement ... to replace the 19.468 MB/s prior"*
and *"the only way any of these seconds stop being analytic."*

**That framing is wrong and the sheet corrects it.** `2.4078` COUNT ticks/B is already a **physical
reference**, not an unmeasured prior:

- `docs/research_notes/2026-11-17_n64_numerics_design_study.md:50` — *"PI | 4,929.45 ms |
  [SIM-TICK] physical reference 2.4078 COUNT ticks/B; no SD latency"*
- `docs/research_notes/archive/2026-11-18_n64_numerics_design_study.pre-final-review.md` —
  *"PI cart→RDRAM | 2.4078 COUNT ticks/B = n MB/s; holds 18.4–19.2 MB/s under CPU and SP DMA load |
  [PHYS] n_probe"*
- measured with `benchmarks/n64/cpu_data_path_probe` at `PI_BYTES = 512 KiB`, whose own source
  comment reads *"~27 ms at the measured 19.47 MB/s fast PI"*.

At `CP0_HZ = 46,875,000` this is 19.468 MB/s. So the **rate is measured**; what is analytic is the
**byte count** in the ledger, not the rate.

What is genuinely untested, and the only thing this run is for:

> Does 2.4078 ticks/B — established at 512 KiB in a short window — hold for a **sustained
> 18,361,720 B stream**, and does PI cost stay additive with concurrent CPU/SP work at that scale?

## 2. Falsifiable prediction (state it before the run)

Adopted policy is λ=0.01, pack = 18,361,720 B (`PEBBLE25_POLICY_DECISION.json`).

| sustained rate | predicted stream time for 18,361,720 B |
|---|---:|
| 19.468 MB/s (2.4078 ticks/B) | **0.9432 s** |
| 19.2 MB/s (loaded upper) | 0.9563 s |
| 18.4 MB/s (loaded lower) | 0.9979 s |

**Decision rule, fixed now:**
- measured sustained rate ≥ 18.4 MB/s → the ledger's PI term is confirmed at pack scale and step 9
  retires as *"confirmed, not replaced"*. No s/token figure changes.
- measured sustained rate < 18.4 MB/s → every π-based s/token figure in the 25M ledger inflates by
  the ratio and **must be restated**; that is a real correction, not a caveat.

Do not tune anything to hit 19.468. A low number is the informative outcome.

## 3. ROM

Reuse **`benchmarks/n64/cpu_data_path_probe`**. It already measures cart PI reads with:
`PI_BYTES = 512 KiB`, `dom1_fast` = 5/4/15/0, `dom1_control` = 5/5/15/1, payload verified by
`pi_data_ok()`, PI byte counter `pib[]` from the hardware `PI_DRAM` register.

Do not write a new ROM unless parameterising the chunk count is genuinely impossible in the
existing one. If a change is required it must call `t64_crash_recovery_install()` first and
`t64_status_init(...)`, with status updates kept **outside** timed windows, per
`docs/AGENT_REFERENCE_DETAIL.md`.

## 4. What to add — sustained mode

A sustained mode that issues sequential PI DMAs totalling exactly **18,361,720 B** (35 × 512 KiB
= 18,350,080 B plus a final 11,640 B partial), times the whole sequence with one COUNT pair, and
verifies payload on a sample (first, middle, last word — the full verify is 27 ms of CPU and must
stay outside the timed window). Report total bytes, total ticks, effective MB/s, effective
ticks/B.

## 5. Trials and controls

- ≥ **30 repetitions** of the sustained stream; report min / median / max and the tick spread.
- **Anchor:** a 512 KiB single-chunk read must reproduce ≈ 19.47 MB/s. If it does not, the setup
  differs from `n_probe` and the run is invalid — say so rather than reporting the sweep.
- **Load matrix** (already supported): PI-only idle; PI + concurrent CPU RDRAM read; PI +
  concurrent SP DMA. This is the part that tests the additive assumption the ledger makes.
- **Chunk sweep:** 64 KiB, 256 KiB, 512 KiB, 1 MiB, 2 MiB — to show where effective rate flattens
  (per-chunk overhead vs steady state).

## 6. Priority order if the window is tight

1. Anchor (512 KiB, must reproduce 19.47)
2. Sustained 18,361,720 B, PI-only
3. Load matrix at the sustained size
4. Chunk sweep

Stop after 1–2 if the window closes; 1–2 alone answer the question.

## 7. Constraints

- Read-only. No writes to cart flash, no ROM slot erasure beyond loading this build.
- No model execution, no token generation, no QAT, no GPU, no RSP kernel work.
- SC64 exclusive admission through dispatch (`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`); wrap in
  `scripts/sc64_lock.py` `with sc64_session(...)`; recover with `scripts/sc64_console_reset.py`.
- No other console work in the window (lease condition).
- Preserve failed or surprising runs; do not re-tune the fixture to make the anchor pass silently.

## 8. Deliverable

A receipt directory under `/Volumes/NVM/Tensor64-Private/results/` with: the sustained MB/s and
ticks/B, the chunk sweep, the load matrix, the anchor reproduction, raw logs, the build SHA, and a
`SHA256SUMS`. Report the numbers and the anchor verdict in the bead; tensor64-lead restates any
ledger figures.

## 9. Not claimed by this run

- no fidelity, KL, argmax or quality claim
- no tok/s for the model — a PI stream rate is one term of the ledger, not a token rate
- nothing about SD, SP compute, RSP kernels or emulator behaviour
