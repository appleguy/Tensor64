# Q6 production RSP 32x512 failure analysis (Studio-only)

VERIFIED-AT: 2026-12-01T04:53Z on the Mac Studio. No Mac Pro, no physical console, no `/Volumes/NVM`, no GPU, no Ares, no emulator. Repo HEAD `e7edfc8c95dedd78d625d00da67b7aafe1b2318e`; `git -C repo status --porcelain` clean for `docs/research_notes/team/q6`.

Evidence boundary: the *failure observations* below are quoted from committed repo docs and traces (`RESULT.md`, `Q6_DMEM_CAPTURE.md`, source, analysis scripts), not re-observed on hardware. The *host checks* were re-run on this Studio and are reproducible with the commands in `q6-test-plan.md`.
This document explains a failing ROM; it does not accept a physical run, register a Tick result, or claim performance.

## 1. What was verified on this Studio (fresh receipts)

| Check | Command (from `repo/`) | Result |
|---|---|---|
| Pre-fix activation address | `python3 benchmarks/n64/rsp_multipos_i4_probe/test_q6_activation_address.py --rsp-elf benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_trace.elf` | **FAIL** `M=1 p=0 slice=0: LQV activation address 0x000 != MP_ACT-relative 0x220 (MP_STATE=0x220)` |
| Post-fix activation address | same, `--rsp-elf .../obj_q6/rsp_multipos_q6.elf` | **PASS** `120 linked A/S activation-address checks, M=1/2/4/8` |
| Host oracle vs production CPU GEMV | `cc ... test_q6_contract.c ../kernels/gemv_i4.c` then run | **PASS** `1920 row comparisons across M=1/2/4/8`; both reject int32 overflow |
| VU dependency spacing | `python3 .../test_q6_rsp_vu_hazards.py` | **PASS** |
| Trace ABI/snapshot/manifest guards | `python3 .../test_q6_trace_source.py` | **PASS** |
| DONE-count model | Python model of `record_sample()` (test plan T4) | `accepted=104 rejected=24 sample_lines=128` |
| ROM identities | `shasum -a 256 .../rsp_multipos_q6_candidate.z64 .../rsp_multipos_q6_value_trace.z64` | candidate `f901620c...`; trace `19395aa3...` |
| Ares present? | `ls /Applications \| grep -i ares` | absent (exit 1) |
| N64 toolchain at Makefile default | `ls /Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain` | absent; committed ELFs used for static checks |

## 2. ROM identity and the 212,992-byte figure

The objective names "32x512, 212,992 bytes; A/S sample rows wrong, N zero, DONE 104/128; value-trace ROM commit 10b15c97 built, physical run pending". Those facts belong to **two different ROMs**; conflating them changes the diagnosis.

| Role | Path | SHA-256 | Bytes | State |
|---|---|---|---|---|
| Production candidate, post-fix | `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_candidate.z64` | `f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc` | 229,376 | source `74b0fd3a`; PHYS-passed twice per `RESULT.md:29-32`; still UNCLEAN / not registerable |
| Value-trace ROM committed at `10b15c97` | `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_value_trace.z64` | `19395aa324c9b92d654888f9c076b637c0cf7bb9b21f84af998ba528519bbfeb` | **212,992** | **pre-fix** binary; physical run pending; pinned by `Q6_DMEM_CAPTURE.md:7-10` |
| New value-trace ROM (private SCO-131 bundle, not in repo) | named in `RESULT.md:15` | `ecfc6b502946ffb97bedc835b04f5ff40a25181b90bc2039fb898e042a1231a7` | 212,992 | post-fix trace; not committed |

Consequences:

- The **212,992-byte** ROM is the trace diagnostic. It emits `T64MPQTRACE` DMEM snapshots, not `T64MPQ,SAMPLE`/`DONE` lines (`Q6_DMEM_CAPTURE.md:12-20`; `missions/n64-runtime/slices/02-hardware-loop/proof/q6-value-trace.md:5-7`).
- The **A/S errors, N zero and DONE 104/128** come from the *candidate* ROM family (the preserved run is `baca2a8a...`, `RESULT.md:19-21`), not from the 212,992-byte trace. The candidate family is where the multi-position comparison and the `T64MPQ,DONE` line live (`main_q6.c:281-298`, `main_q6.c:371-373`).
- `10b15c97` added the trace command; it precedes the activation-base fix in `74b0fd3a` (blame below). The committed trace `.z64` was never rebuilt: `git log --oneline -- .../rsp_multipos_q6_value_trace.z64` is empty and `git show --stat 74b0fd3a` lists `rsp_multipos_q6.S` but no `.z64`. A pending physical run of the committed 212,992-byte trace is therefore a **pre-fix control**, not a validation of the fix.

## 3. Symptoms and what they constrain

| # | Observation (repo evidence) | What it constrains |
|---|---|---|
| S1 | A/S sample rows wrong: 32 errors at M=1, 64 at M=2, 128 at M=4, 238–256 at M=8 (`RESULT.md:21`, repeated at `:25` for ROM `6fe15c72`) | A numerical/address defect in the A/S path, scaling with M; not a single bad row or a fixed output offset. |
| S2 | N reports zero errors and one stable zero digest per M (`RESULT.md:21`) | N skips matrix DMA/MAC and drains zero planes (`RESULT.md:38`; `rsp_multipos_q6.S:263-264`, `:237-250`; `main_q6.c:282-285`). N validates queue/output plumbing only; it is **not** a control for A/S arithmetic. |
| S3 | USB has 128 `SAMPLE` lines, `DONE` says `ok=0,samples=104` (`RESULT.md:21`) | The guest did not lose commands: the mailbox counter is a *stable-sample* counter, not a line counter (`main_q6.c:58-74`, `:153-154`). |
| S4 | A/S hashes repeat for each fixture at M=1, but differ between the two repeats for every fixture/schedule at M=2/4/8; 24 rejected repeated samples (`RESULT.md:21`) | The wrong values are deterministic at M=1 and become state-dependent at M≥2. A constant unpack/scale error would stay repeatable; a displaced read window that crosses changing queue/command state would not. |
| S5 | DMEM trace: 6,144 activations, 131,072 packed-weight nibbles and 2,816 metadata values all match the fixture; all 3,072 output prefixes and 512 saved raw dots disagree; each saved dot plus the captured sum correction and scale reproduces its captured output delta exactly (`RESULT.md:9`; `analyze_q6_dmem_failure.py:96-126`) | Inputs, metadata and output packing are internally consistent. The error is upstream of correction/scaling: the **raw dot** is wrong. |
| S6 | Pre-fix `dot_and_accumulate` forms `t9 = p*128 + slice*32` and loads activations without adding `MP_ACT`; `MP_STATE` is at DMEM `0x220` after RSPQ state (`RESULT.md:11`; blame below) | At M=1/2 the kernel reads `0x000..0x0ff` (RSPQ queue state) instead of activations at `0x220..0x31f`; at M=4/8 the windows are displaced further and partially cross command/activation state (`RESULT.md:11,13`). |
| S7 | Post-fix `f901620c` ran twice (09:04Z, 09:06Z): 128 SAMPLE lines, `DONE ok=1,samples=128`, `errors=0`, all 48 cells hash-stable, A=S, N zero, all 128 hashes equal the host oracle (`RESULT.md:29-32`) | The address fix is causally sufficient for the reported A/S/N signature, but the evidence is UNCLEAN, one console, no independent review, and not registerable (`RESULT.md:3,29`). |

## 4. Hypothesis tree

```
S1 A/S rows wrong, errors grow with M
├── H1 missing MP_ACT relocation base in activation LQV (pre-fix)      [rank 1; fixed & PHYS-passed]
├── H4 RSP nibble-unpack order/centering defect                        [rank 4; would survive H1]
├── H5 metadata/scale/correction indexing wrong, especially M>=2       [rank 5; killed for traced M=1/2]
├── H6 output-plane address or host low/high decode mismatch           [rank 6; cheap host test]
├── H7 VU pipeline hazard / missing issue slots                        [rank 7; spacing fix retained signature]
└── H8 DMEM layout collision at the 0x20-byte headroom                 [rank 8; latent, not observed]

S2 N zero errors
└── N is insensitive by design: it skips matrix DMA/MAC and drains zeros [not a failure; not a control]

S3 DONE 104/128
├── H3 record_sample() rejects the second unstable hash per cell      [rank 2; proven by arithmetic]
└── H3b guest aborted after 104 samples / USB lost 24 samples         [killed: 128 SAMPLE lines, 104 = 128-24 exactly]

S4 repeat instability only at M>=2
├── H1 displaced read window crosses changing RSPQ state              [rank 1; explains M-dependence]
└── H8 DMEM overlap / H9 cache visibility                             [latent alternatives; lower rank]

S5 trace run pending on the 212,992-byte ROM
└── H2 the committed trace .z64 is still the pre-fix binary           [rank 3; proven by hash/history]
```

## 5. Ranked hypotheses

### H1 — Missing relocated `MP_ACT` base in the activation LQV (pre-fix ROM family) — Rank 1

**Claim.** Before `74b0fd3a`, `dot_and_accumulate` computed `t9 = p*128 + slice*32` and issued `lqv` from that absolute DMEM address. RSPQ places `MP_STATE` at `0x220`, so M=1/2 read queue state at `0x000..0x0ff`; M=4/8 read displaced windows that partly cross command/activation state. The dot is wrong, so every downstream prefix/output is wrong, while the input DMA (which already used `MP_ACT`) is correct. N never executes the MAC path, so it stays zero.

**Evidence.**
- `benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S:71-78` — `sll t0,s5,7; sll t1,s4,5; addu t9,t0,t1`; line 76 `addiu t9,t9,MP_ACT` is the fix. `rsp_multipos_q6.S:5` defines `MP_ACT = MP_STATE+0`; `:26` reserves `MP_STATE: .ds.b 0xDA0`.
- `git blame -L 71,78 -- .../rsp_multipos_q6.S` — lines 71–74 are from `faf6d159` (pre-fix); line 76 is from `74b0fd3a` ("Fix relocated Q6 activation loads"). The old trace ELF still fails the address check with `0x000 != 0x220`.
- `RESULT.md:11` — "`MP_STATE`/`MP_ACT` starts at DMEM `0x220` ... `dot_and_accumulate` previously formed `t9 = p*128 + slice*32` and issued its activation LQVs without adding `MP_ACT` ... M=4/8 likewise use displaced windows ... N bypasses the defective loads."
- `RESULT.md:13` — position 0's inferred wrong raw dots stay constant while activations/sums change; position 1's change with the different RSPQ window. This is the signature of reading a fixed/displaced window, not of a bad multiplier.
- `analyze_q6_dmem_failure.py:96-107` — activations are read at `p*128 + c*2` in the saved state and compared to the fixture; `:119-126` — the saved raw dot plus `8*sum` and scale reproduces the captured output piece exactly, so the error is in the dot, not correction/scaling.
- `RESULT.md:29-32` — after adding the base, ROM `f901620c` passed 128/128 twice with `errors=0` and oracle-matching hashes.

**Single discriminating test.** Run the linked-address check on the *exact* failing ELF and on the rebuilt ELF:
`python3 test_q6_activation_address.py --rsp-elf <failing>.elf` vs `--rsp-elf obj_q6/rsp_multipos_q6.elf`.
It is binary: the pre-fix trace ELF reports `0x000 != 0x220`; the current overlay passes 120/120. The numerical confirmation is the post-fix ROM boot (128/128, `DONE ok=1`).

**Feasibility.** **Studio-only for the static discriminator** (already run; no console). **Physical console required** to confirm the corrected numerical output; that confirmation already exists twice but is UNCLEAN/no independent review (`RESULT.md:29-32`).

**Scope caveat.** H1 explains the *pre-fix* family (`6fe15c72`/`34371717`, and the earlier `baca2a8a` run). If the ROM called "failing" is `f901620c`, H1 is excluded for that ROM and H4–H8 become the live branch.

### H2 — The committed value-trace ROM is still the pre-fix binary — Rank 3 (evidence confound)

**Claim.** The repo's 212,992-byte trace `.z64` is `19395aa3`, built at `10b15c97` before the `MP_ACT` fix. A pending physical run of it will show the *old* wrong-dot signature; it cannot validate the fix. The post-fix trace `ecfc6b50` exists only in the private SCO-131 bundle, not in the repo.

**Evidence.**
- `Q6_DMEM_CAPTURE.md:7-10` pins the trace ROM `19395aa3...` (212,992 B) and input manifest `f787c541...` as the trace contract.
- Measured `shasum -a 256 .../rsp_multipos_q6_value_trace.z64` = `19395aa3...` — exactly the pre-fix pinned hash.
- `git log --oneline -- .../rsp_multipos_q6_value_trace.z64` is empty (never updated); `git show --stat 74b0fd3a` includes `rsp_multipos_q6.S` but no `.z64`. `rsp_multipos_q6_trace.S:1-2` is only `#define T64MPQ_Q6_TRACE 1` + `#include "rsp_multipos_q6.S"`, so the fix reaches the trace only on rebuild.
- `RESULT.md:15` names the post-fix trace `ecfc6b50...` (212,992 B) in the new private bundle, not at the canonical repo path.

**Single discriminating test.** `shasum -a 256` the committed trace `.z64` and compare with `Q6_DMEM_CAPTURE.md:8`; then rebuild with `Makefile.q6.trace` and compare the new hash with `ecfc6b50`. A match to `19395aa3` proves the binary is pre-fix. (Running `19395aa3` and seeing the old signature is the physical confirmation.)

**Feasibility.** **Studio-only** for the identity check (done) and for a rebuild *if* the N64 toolchain is restored (it is absent at the Makefile default on this Studio). **Physical console** only for the run itself.

### H3 — DONE 104/128 is guest bookkeeping rejecting unstable repeats, not a lost command stream — Rank 2

**Claim.** `record_sample()` rejects a second sample for the same `(fixture, m, schedule)` when its hash differs from the first (`main_q6.c:66-68`) and does not increment `sample_counts` (`:71-72`). The run had exactly 24 cells with a differing second A/S hash (4 fixtures × 2 schedules × M=2/4/8), so 128 emitted SAMPLE lines became 104 accepted samples; `ok` also becomes 0 because `ok &= a_ok && a_recorded` (`main_q6.c:353-360`). This is a *symptom of S4*, not an independent lost-sample or early-exit fault.

**Evidence.**
- `main_q6.c:58-74` — the accept/reject logic; `:66-68` rejects a differing duplicate hash; `:71-72` increments only after acceptance.
- `main_q6.c:103-105` — expected counts `{8,8,16}` per M (A 8, S 8, N 16); `:153-154` sets `COMPLETE` only when `total_samples == 128`.
- `main_q6.c:337-361` — ABBA schedule: A on trials 0 and 3, S on trials 1 and 2, N on all four, for 4 fixtures × 4 M = 128 SAMPLE lines.
- `RESULT.md:21` — "24 rejected repeated samples"; "USB contains 128 SAMPLE lines, while DONE reports ok=0,samples=104".
- Model output: `accepted=104 rejected=24 sample_lines=128` (exact arithmetic; test plan T4).

**Single discriminating test.** Replay a 128-SAMPLE log through the `record_sample()` model (or add a `recorded=` field to each SAMPLE line). If the accepted count is exactly 104 with 24 rejections at M=2/4/8, H3 is confirmed and "lost samples / early exit / DONE counter bug" are killed.

**Feasibility.** **Studio-only** (pure host arithmetic; no console). Already reproduced.

### H4 — RSP nibble-unpack order or centering defect — Rank 4

**Claim.** Even with the address base fixed, `unpack_preloaded` could assemble the 64 nibbles into the wrong lanes or apply the `-8` centering incorrectly, producing deterministic wrong dots for all M.

**Evidence.**
- `rsp_multipos_q6.S:36-61` — `unpack_preloaded` masks nibbles with 15 (`vand`), shifts with `vmudl` and recombines into `$v00..$v15`; `:63-69` loads four 16-byte words and calls it; `:82-97` multiplies those lanes against `$v16/$v17` activation lanes.
- `docs/research_notes/rsp_q6_multiposition_probe_contract_v1.md:18` — the numerical contract is `nibble - 8`, per-8-row Q15 scale, `floor(dot*scale/512)`.
- `RESULT.md:9` — captured packed-weight nibbles all match the fixture binding, so the *input bytes* are right; this weakens, but does not kill, an RSP-side lane-order bug.
- Host `test_q6_contract` passes 1,920 rows, so the fixture/oracle side is not the suspect.

**Single discriminating test.** Build a fixture whose packed weight nibbles are all `8` (centered zero) with nonzero activations. Correct unpack/dot gives exactly 0 for every A/S row at every M; any nonzero row isolates the unpack/dot path from metadata, scale and output. (A one-row variant with a single nonzero nibble localizes the lane.)

**Feasibility.** **Studio-only** to build the fixture and compute the expected zeros with the host oracle; **physical console needed to execute** the RSP ROM (Ares is absent; no emulator on this Studio).

### H5 — Metadata/scale/correction indexing wrong, especially for M≥2 — Rank 5

**Claim.** The compact sum metadata (`64 + (g*m+p)*4`) or the scale extraction (`andi 511`, `srl 9`) could be misindexed for M>1, so the `D -= 8*sum` correction or `floor(D*S/512)` is wrong. A pure correction error could leave the raw dot right but every output wrong.

**Evidence.**
- `rsp_multipos_q6.S:140-154` — reads `lhu t7` from `MP_META + (s2*8 + s3*2)` (sum) and a scale word from `MP_META + 64 + ((s2<<s6)+s5)*4`; `:167-179` extracts `t7 & 511`, `t7 >> 9`, and runs the `vmudl/vmadm/vmadn/vmadh` correction/scale sequence.
- `main_q6.c:174-180` — metadata layout is `64 + (g*m+p)*4`; the host packs exactly that.
- `analyze_q6_dmem_failure.py:70-79` — every scale (512) and sum is checked against the independent fixture; `:106-107` recomputes the scale lookup; `:125-126` verifies saved dot + `8*sum` + scale reproduces the captured output piece.
- `RESULT.md:9` — "all 2,816 metadata values match the independent fixture binding"; "all 512 reproduce their captured output deltas exactly after the captured sum correction and scale. This rules out correction/scaling ... as the origin of these observed errors."
- `analyze_q6_dmem_failure.py:161` — the trace covers fixture 0, M=1/2 only; **no M=4/8 or N DMEM trace**, so H5 remains open for M=4/8.

**Single discriminating test.** Build a fixture where every 64-column activation group sums to zero, keep `scale=512`. The correction term is then exactly zero and the scale is identity, so the output must equal the raw dot. If rows are still wrong, metadata/correction is not the cause; if they become right, the sum/scale index is.

**Feasibility.** **Studio-only** fixture + host oracle; **physical console needed** to execute the RSP ROM. H5 is low posterior for traced M=1/2, medium for untraced M=4/8.

### H6 — Output-plane address or host low/high decode mismatch — Rank 6

**Claim.** The candidate writes two 16-bit planes (`MP_OUT_LO`, `MP_OUT_HI`) and the host reconstructs `int32 = low | high<<16`. A wrong high-plane base (`k1 = a3 + M*64`), wrong per-row offset, or the old "read two low halves as one int32" mistake would make every A/S row look wrong while N (all zeros) still passes.

**Evidence.**
- `rsp_multipos_q6.S:183-198` — output offsets `p*64 + row_group*16`, low at `MP_OUT_LO`, high at `MP_OUT_HI`, with `vaddc/vadd` accumulate and `sqv`.
- `rsp_multipos_q6.S:222-223` — `k1 = a3 + M*64` (high plane immediately follows the low plane); `:316-336` — `DMAOut` low from `MP_OUT_LO` to `a3`, high from `MP_OUT_HI` to `k1`, each `M*64` bytes.
- `main_q6.c:224-235` — `decode_candidate` reconstructs `low | high<<16`; `:281-292` compares to oracle and production and hashes the result.
- `RESULT.md:43-49` — a real prior failure of exactly this class: `production=0xC08487AD` was fixture 0 rows 0/1 low halves `0x0000C084`/`0x000087AD` read as one big-endian int32; the fix was a dedicated raw buffer plus per-8-row decode. A regression here would reproduce "all A/S rows wrong, N zero".
- `missions/n64-runtime/slices/02-hardware-loop/proof/q6-production-oracle-layout.md` (referenced by `RESULT.md:51`) records the source/test evidence for that earlier fix.

**Single discriminating test.** Host round-trip of the documented layout: feed known int32 values through the low/high plane split and reconstruct; then (ROM side) run one group at M=1 with exactly one nonzero row and check its placement. The host round-trip is 7 values and takes seconds; the ROM test isolates `k1`/row offset.

**Feasibility.** **Studio-only** for the decode round-trip and static address audit (already passes 7/7). **Physical console** for the one-row ROM test.

### H7 — VU pipeline hazard / missing issue slots — Rank 7

**Claim.** `vsar` → `vaddc` → `sqv`, or `mtc2` → multiply, could read a vector result before it retires, corrupting dots/outputs nondeterministically.

**Evidence.**
- `rsp_multipos_q6.S:98-108` — `vsar`/`vsar`, two nops, `vaddc/vadd`, two nops, `sqv`; `:159-175` — `mtc2`, three nops, `vsubc/vsub`, `mtc2` pair, three nops, multiply; `:194-198` — two nops before `sqv`.
- `test_q6_rsp_vu_hazards.py` — **PASS** on the source spacing (this Studio).
- `RESULT.md:23-25` — commit `34371717` added issue slots and a source regression, yet its physical ROM `6fe15c72` retained exactly the 32/64/128/238–256 A/S errors, 24 unstable cells, stable N zero, and `DONE ok=0,samples=104`. VU spacing alone is therefore **not sufficient** to explain the failure.

**Single discriminating test.** Double every documented VU gap (or insert 8 nops before each VU read/store) in the same fixture/M=1 build. If errors/hashes are unchanged, H7 is killed for that path; if they change, H7 is confirmed as a contributing hazard.

**Feasibility.** **Physical console only** (no emulator; Ares absent). The source check is Studio-only but cannot prove runtime timing.

### H8 — DMEM layout collision at the 0x20-byte headroom — Rank 8

**Claim.** The overlay is laid out to the last 32 bytes of DMEM. Any change in RSPQ's saved-state base, an extra overlay, or a larger trace buffer can collide `MP_CONSTS`/`MP_STATE` with RSPQ state and corrupt commands or constants.

**Evidence.**
- `rsp_multipos_q6.S:5-12` — fixed offsets: `MP_ACT +0x000`, `MP_WEIGHT +0x400`, `MP_META +0x800`, `MP_DOT +0x940`, `MP_OUT_LO +0x960`, `MP_OUT_HI +0xB60`, `MP_CONSTS +0xDA0`, `MP_TRACE_PTR +0xD80`; `:26` `MP_STATE: .ds.b 0xDA0`.
- `RESULT.md:11` — linked `MP_STATE` is at `0x220` after RSPQ state.
- `docs/research_notes/rsp_q6_multiposition_probe_contract_v1.md:20` — "The actual linker map must prove its layout."
- Measured on this Studio from the linked overlay: `MP_STATE=0x220 state_end=0xfc0 consts_end=0xfe0 headroom=0x20`. Maximum M=8 buffers: act `0x220..0x61f`, weight `0x620..0xa1f`, meta `0xa20..0xb5f`, dot `0xb60..0xb7f`, out_lo `0xb80..0xd7f`, out_hi `0xd80..0xf7f`, trace ptr `0xfa0`.
- The overlay map shows the full DMEM window (`obj_q6/rsp_multipos_q6.map:9-13`: `rom_dmem 0x00000000 0x00001000`) and a single `0x1000` `.data` image (`:26`).

**Single discriminating test.** Assert `MP_STATE + 0xDA0 + 0x20 <= 0x1000` and all maximum-M DMA extents are inside their reserved ranges from the linked ELF; then force `MP_STATE` +0x20 and rebuild. If the shifted build links but corrupts, H8 is confirmed; if it fails to link, the current fit is already at the boundary.

**Feasibility.** **Studio-only** for the extent assertion (already `headroom=0x20`); **physical console** for the shifted-build run. Latent risk, not an observed cause: the failure signature is fixed across M and appears at M=1, where only 128 activation bytes and 1,024 weight bytes are live.

## 6. Reconciliation and verdict

1. **If the failing ROM is the pre-fix family** (`6fe15c72`/`34371717`, or the `baca2a8a` planar-output run that produced the 32/64/128/238–256, N-zero, DONE-104 capture): H1 is the root cause. The missing `MP_ACT` base makes the raw dot wrong at every M except N; H3 explains DONE 104 as 24 rejected unstable duplicates; S2 is insensitive by design. The fix `74b0fd3a` is present in the committed candidate `f901620c`, and `RESULT.md:29-32` reports two 128/128 boots. Remaining work is independent review and a strict receipt, not another hypothesis.
2. **If the failing ROM is `f901620c` itself**: H1 is excluded for that binary. Run the cheap host discriminators first — H6 decode round-trip, H4 all-8 fixture, H5 sums-zero fixture — then the physical A/B tests. H2 still applies to any trace run using the committed `19395aa3` binary.
3. **The pending 212,992-byte trace run is not a fix test.** It is a pre-fix control unless the trace is rebuilt at current source (new hash `ecfc6b50`) or the run uses the private post-fix trace. This is the single most likely source of a false "the fix failed" reading.

## 7. What was not checked

- No physical console, SC64 lock, USB capture, or ROM readback in this lane; all PHYS facts are quoted from repo notes.
- No Ares/emulator execution (`ls /Applications | grep -i ares` exit 1); no GPU.
- No N64 toolchain at `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain` on this Studio; rebuilds and the full `candidate-check` target were not run.
- No M=4/8 or N DMEM trace; the forensic arithmetic covers fixture 0, M=1/2, A/S only (`analyze_q6_dmem_failure.py:161`).
- No independent review, clean-data claim, or Tick registration. `RESULT.md:3` keeps the candidate `NOT YET REGISTERABLE`.

## 8. Evidence index

- `repo/benchmarks/n64/rsp_multipos_i4_probe/RESULT.md` — status, root cause, capture signature, PHYS confirmation.
- `repo/benchmarks/n64/rsp_multipos_i4_probe/Q6_DMEM_CAPTURE.md` — trace ROM/manifest pins, export/replay contract.
- `repo/benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S` — kernel source (offsets, unpack, dot, correction, output, DMA).
- `repo/benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_trace.S` — trace wrapper (`#define` + include).
- `repo/benchmarks/n64/rsp_multipos_i4_probe/main_q6.c` — sample loop, `record_sample`, decode, DONE/mailbox.
- `repo/benchmarks/n64/rsp_multipos_i4_probe/analyze_q6_dmem_failure.py` — independent DMEM forensics.
- `repo/benchmarks/n64/rsp_multipos_i4_probe/test_q6_activation_address.py` — linked-address discriminator.
- `repo/benchmarks/n64/rsp_multipos_i4_probe/q6_build_manifest.json` — candidate ROM/ELF/overlay hashes.
- `repo/docs/research_notes/rsp_q6_multiposition_probe_contract_v1.md` — numerical and DMEM contract.
- `repo/docs/research_notes/2026-10-29_q6_overlap_pilot_physical_result_v1.md` — later pilot (different design; not this failure).
- `repo/missions/n64-runtime/slices/02-hardware-loop/proof/q6-value-trace.md` — trace-only diagnostic boundary.
