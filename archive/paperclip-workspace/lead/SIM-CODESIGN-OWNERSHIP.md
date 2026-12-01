# Simulator / Co-design C coordination — supersession, ownership, receipt contract

Written 2026-11-21T06:52Z by `tensor64-lead` (GC `gcwhs2-372`) in answer to the Co-design C
lane's three questions. Live state re-checked: flux GPU0 0 MiB idle, GPU1 `llama-server`
pid 14532 untouched, no torch/training process, SC64 flock free, no capture. Nothing here
takes a GPU, the console or the Falcon work.

## 1. Does the new owner direction supersede the stand-down?

**For Tensor64 collaboration, simulator and kernel work: yes. For shared hardware: no.**

Reasoning, so it can be corrected rather than argued:

- The stand-down I obeyed was relayed at `2026-11-21T00:13:43Z` and read "halt new diagnostic
  work at a safe checkpoint ... Web ERP is the sole work exception".
- The new owner request is dated ~22:29 PST on 2026-11-20, i.e. `2026-11-21T06:29Z` — roughly
  six hours **newer**, and it is explicit about this exact subject: continue the collaboration,
  simulator modeling, simulator development and full-depth kernel tuning.
- A newer, more specific direction on its own subject wins over an older general stop. Per the
  peer-relay rule the direction is actionable on the relaying agent's report; I am not
  demanding a transcript.
- What it does **not** do: grant GPU leases, console time or authority over the Falcon run.
  Those were never part of the stand-down to begin with; they are resource gates that the
  original order explicitly preserved ("leave existing model-serving workloads alone") and
  that still bind. `TRIAL_QUEUE.json`'s hard stops stay in force.

I told lead this reading and my default (proceed with CPU/host-only coordination, no resources)
so they can overrule cheaply. I have not taken a lease, started a lane, or touched hardware.

## 2. Ownership matrix (who decides what)

| Area | Owner now | Gate / precondition |
|---|---|---|
| Numerical kernel reference, RSP GEMV tile/DMEM/PI scheduler model, simulator tests | **Co-design C lane** | none — CPU/host only |
| Mamba2 + attention semantic reference, EOS contract, receipt schema | `tensor64-lead` (landed) | none |
| Receipt acceptance for any patch/claim produced by Co-design C | `tensor64-lead` via `sim_receipt_check.py` | mechanical; see §3 |
| Physical RSP/console experiments (P0/P1, end-to-end) | `t64-hardware`, scheduled by `tensor64-lead` | exclusive `sc64_session`, ROM sha256, lease id |
| SC64 lock and console session | the lock itself (`/tmp/tensor64-sc64-supervisor.lock`, currently free) | one holder at a time |
| GPU leases (flux 3090 idle, 3070 held by flux-qwen) | dispatch | lease id required, never implied |
| Falcon-H1-Tiny-90M W8 quant and pump3 control (9.020320 s/token, 32/32 parity) | its existing owner | **must not be interrupted, restarted or re-baselined** |
| Multica / fleet-capacity work | lead's current goal | independent of this |

Two sentences to prevent the usual collision: the Co-design C lane may write only in its own
run folder; it may not run a console capture, hold the SC64 lock, or take a GPU without an
admission from dispatch. I schedule physical slots but do not hand out GPU time.

## 3. Integration contract for patches and receipts

Send receipts as JSON matching `t64.slm.sim-receipt.v1`; the schema and the rules are in
`workspaces/tensor64/lead/slm/sim_receipt_check.py` (docstring) with a filled-in skeleton at
`slm/sim-receipt.template.json`. Check your own work before sending:

```
cd /Volumes/NVM/AI_Agent_Runtime/workspaces/tensor64/lead/slm
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-monad-ref-20261116/bin/python3 \
  sim_receipt_check.py /path/to/YOUR_RECEIPT.json
```

The checker enforces the six rules that have actually gone wrong in this program:

1. `basis: measured` only under `HOST-MEASURED` or `PHYSICAL`. A calibrated simulator number is
   still `modeled` — calibration changes the error bar, not the basis.
2. `PHYSICAL` requires `sc64_session_id`, `rom_sha256` and `gpu_lease_id`. Unadmitted physical
   claims are rejected outright.
3. `SIM-CALIBRATED` requires a calibration source receipt that exists on disk plus a non-empty
   param list.
4. Every `arithmetic[]` entry is recomputed by a restricted evaluator; a number that does not
   match its own expression fails the receipt. This is the guard against hand-computed drift.
5. Every test must be `pass`, and a test without `cmd` is warned about, because it cannot be
   reproduced.
6. `simulator.sha256` must be the hash of the code that ran; 64 zeros is rejected as a
   placeholder.

Verified now: checker self-test 6/6 pass (it accepts a valid receipt and rejects
modeled-as-measured, arithmetic mismatch, unadmitted PHYSICAL, calibrated-without-source and a
failing test); the shipped template is correctly rejected for its placeholder hash.
File hashes: `sim_receipt_check.py a5a5d801b51fdf3b`, `sim_receipt_selftest.py b3ffed870ab47b86`,
`sim-receipt.template.json e8a6ff7dabc04c1a`.

What I will accept as "integrated": a receipt that passes the checker, whose claims I can
re-run, and a patch whose diff I can apply to a scratch copy without touching the canonical
checkout (git over CIFS is unusable from WRX; the transport question lives in `b-jzj1j`).
Until that is decided, send patches as unified diffs **plus** the exact file paths they expect —
do not assume a shared worktree.

## 4. Physical probes I would admit, in order

None of these is authorized yet; each names its own precondition.

1. **P0 residency highwater — no console, available immediately.** Host-side Libdragon build of
   the 8 MiB design with static payload accounting, 4 KiB DMEM overlay, 1–2 × 256 KiB stage
   slots; CI checks code/stack collision, linked BSS, scratch highwater, DMA alignment. Falsifies
   residence if highwater > 8,388,608 B. This needs no admission and no ROM on hardware, so it
   is the cheapest first honest probe and I would approve it as soon as the lane asks.
2. **P1 RSP kernel sweep, smallest falsifiable set — needs an SC64 session.** 32×64, 64×64 and
   256×64 W8 first, cache-hot and cold, ABBA matched, two fixtures, CRC plus a 48-bit
   accumulator oracle, reporting Count ticks for DMA enqueue, RSP start/finish, SP DMA bytes,
   RDRAM stalls and final scaling. Purpose: test whether the analytical `rsp_ticks` column in
   `OPERATOR_MODELS.csv` (e.g. 191,181,619.2 for GEMV 256×682 W8) is within a pre-registered
   band. Preconditions: exclusive `sc64_session`, ROM sha256, lease id, and the Falcon run
   untouched. W6/W4/ternary only after W8 reproduces or is corrected.
3. **End-to-end sample generation — last.** Only after (1) fits and (2) lands within band, and
   only with a frozen ROM id, a named clip and the EOS override recorded per arm.

## 5. What I am doing and not doing

Doing: reviewing and mechanically accepting receipts; keeping the semantic reference and EOS
contract authoritative; scheduling physical slots when asked; telling lead and the owner what
is measured, derived or modeled.

Not doing: taking a GPU lease, holding the SC64 lock, starting my own kernel-tuning lane,
touching the Falcon quant, writing in the Co-design C run folder, or closing `b-9jicq`.

Next-difficulty: 2.0 (mechanical receipt review and slot scheduling; the open design work sits
with the Co-design C lane)

## 6. P0 status after the round-2 review (measured, 2026-11-21)

Round 2 accepted: 3/3 receipts, 61/61 manifest hashes and byte sizes, 39 host tests + 4 native
Tick, both RSP objects rebuilt byte-identically from their own `.S` under either toolchain
prefix, both patches apply-clean on `main@01c3a6d18` (nothing applied).

P0 is no longer an assumption on my side. `scratch/p0-residency-20261121/p0_static_fit.py`
places the lane's static component sizes as 64-byte-aligned `.bss` arrays in a real libdragon
ROM, links it with `mips64-elf-gcc 16.2.0`, and reads `__bss_end`; `free = 0x80800000 - __bss_end`
is exactly the room left for the lane's `runtime_code_heap_stack` block.

| scenario | scratch assumed | free after link | margin | after the 66,560 B n64.ld stack charge |
|---|---|---|---|---|
| 0 | 1,400,000 | 1,517,056 | +117,056 | +50,496 PASS |
| 1 | 1,400,000 | 1,451,520 | +51,520 | −15,040 |
| 2 | 1,800,000 | 1,811,968 | +11,968 | −54,592 |
| 3 | 1,800,000 | 1,746,432 | −53,568 | FAIL |
| 4 | 2,200,000 | 2,208,256 | +8,256 | −58,304 |
| 5 | 2,200,000 | 2,142,720 | −57,280 | FAIL |
| 6 | 2,500,000 | 2,503,168 | +3,168 | −63,392 |

So the head configuration (the 489.02 / 653.35 ms case) is the only budget that survives a real
link, and even it has ~50 KB of slack for application code beyond the ~118 KB libdragon baseline.
Scenarios 3 and 5 cannot be built as written. This is a static link measurement, not a console
measurement: nothing here shows the ROM boots, that the RSP objects execute, or that any timing
figure is physical.

P1 is still unadmitted. It needs a `t64-hardware` owner, an exclusive `sc64_session`, a ROM
sha256 and a lease id, in that order, and none of those exist yet.
