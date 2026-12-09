# SC64 E3 boot-failure bisect plan (2026-12-08)

Status: step A flashed 11:34 PST, awaiting owner power-cycle + video report.
Owner authorization: 9:11 / 9:15 AM (flash the attached cart), 10:59 AM (restore),
11:09 AM (proceed with bisect; owner will cycle on request).

## 1. What failed

| item | value |
|---|---|
| image | E3 JED `226b0113cf0b` in package `046a0e05af8a` (2,097,040 B) |
| flashed | 2026-12-08 09:24–09:28 PST on SC64A9NQ69, USB, `firmware update` |
| symptom | no video in menu-from-SD or ROM boot mode, across two power cycles (10:19, 10:56) and a cart reseat (10:59) |
| cart USB | alive throughout (info v2.20.2, 3.29 V / 40 C) |
| guest AUX | silent: Halt and Reboot warnings on every upload while alive |
| CIC | `Unavailable` right after update and at 10:57 (post power cycle); stock read `Compare algorithm` before the flash and `ID` after restore |
| PI I/O | `0x1FFF000C 4 bytes read` under E3; `0x00000000` after restore |
| recovery | stock `a18e37fa` restored over USB 11:01–11:06, park ROM staged, video confirmed 11:09 |

Different from the 2026-11-14 profiler failure (`76ef313f`, package `99921158`):
that image sat at CIC step 8 `Compare algorithm` (normal compare mode), AUX
silent, guest printed only `[Debug]: Started`. E3 reports no CIC step at all
after a real power cycle, i.e. the failure is earlier than CIC compare.
Caveat: the CIC report is produced by the same FPGA, and E3's only RTL change
is in the PI read path, so `Unavailable` is consistent with, not proof of, a
boot-header read failure. Step A decides.

## 1a. Root cause of step A + E3 (2026-12-08 12:10 PST)

The Dec-8 build trees are **upstream main**, not the installed **v2.20.2**
firmware source. Compared against a fresh clone of the public repo at tag
`v2.20.2` (commit `18041e25`):

- `fw/rtl/n64/n64_cic.sv` differs in the CIC register readout the MCU consumes:
  main returns `{checksum[39:32], checksum[47:40], seed, 5'd0, disabled, 64dd,
  region}`; v2.20.2 returns `{disabled, 64dd, region, seed, checksum[47:32]}`,
  and the low checksum word is byte-swapped on main. A v2.20.2 MCU reading a
  main-built FPGA sees a swapped/garbled CIC seed and checksum, which is what
  the `Current CIC step: Unavailable` readout reflects.
- `fw/rtl/serv/*` differs (different SERV CPU revision), as do the `.ldf` and
  the serv file set.
- The November `src_stock` / `src_prof_tap` trees (JED `4d450c6e`, the image
  that booted on 11-13) match v2.20.2 RTL, which is why that image booted.
- `n64_pi.sv` and `n64_pi_fifo.sv` are byte-identical between v2.20.2 and main,
  so the E3 patch applies cleanly to the correct base.

Consequence: step A failed because the base was wrong, not because the flow is
broken, and E3's boot failure is confounded by the same mismatch. The bisect
restarts on the v2.20.2 base: `v2202_stock` (A2) first, then `v2202_e3` (the
single PI hunk on v2.20.2).

## 1b. Second root cause: the v2.20.2 tag's SERV does not boot (2026-12-08 13:24 PST)

A3 = the November `src_stock` JED `f50477c9` (clean stock, built 2026-11-10
in the same container and flow) was flashed at 13:02 and **boots**: guest USB
shows `[Debug]: Started`, 320x240 screenshots, `T64STATUS phase=BOOT` then
`phase=IDLE` (park ROM). A2 = the v2.20.2-tag stock rebuild `8354a0b0` does not
boot (no guest USB, CIC `Unavailable`, PI I/O `0x1FFF000C`).

A2 vs A3 differ only in `fw/rtl/serv`: the tag carries a newer SERV CPU
(adds `serv_aligner.v`, `serv_compdec.v`, `serv_csr.v`; seven other serv files
differ). Same `build.tcl`, `.lpf`, `.sty`, same pin map (103 pins, zero diff),
same Diamond 3.13.0.56.2 container. So the tag source does not reproduce the
shipped FPGA; the November tree does.

Consequence: the bisect base is the November `src_stock` tree, not the tag.
E3 is rebuilt there (`srcstock_e3`) and, for the record, on the tag
(`v2202_e3`). `n64_pi.sv` is byte-identical between the two bases
(sha `2a6dc471`), so the PI hunk is a clean single variable.

## 2. Build facts that change the bisect

- E3's JED was built **without** the repo PI constraint LPF. `map` used only
  `sc64_impl1_synplify.lpf` + `sc64.lpf`; the PI LPF was appended to the `.prf`
  **post-route** for sign-off only (gateware.md §5.1/§6). So there is no
  "A + LPF" variable inside E3, and step B of the lead's plan is not needed to
  explain the failure.
- The whole stock -> E3 RTL delta is **one hunk** in `fw/rtl/n64/n64_pi.sv`
  (14 added lines: three `(* keep *)` wires and a 5-line early-output select).
  E (`3154c5bb`) and E2 (`3ff843f8`) are alternate forms of the same idea, not
  cumulative patches, and both are already routed.
- Builds: same `sc64env:v1.10` container, but `--mac-address
  02:54:36:34:53:43` (the license HOSTID `025436345343`; the gateware.md §6
  string `02:54:36:34:53` is a typo and Docker rejects it).
- JED hashes and timing for the (wrong-base) main trees, from gateware.md §5.1:

| tree | JED sha256 | best slack | fmax | setup/hold err |
|---|---|---|---|---|
| stock rebuild | `e3e701d5a4ba` | +0.201 ns | 102.934 MHz | 0 / 0 |
| E | `3154c5bbab02` | -0.297 ns | 97.116 MHz | 3 / 0 |
| E2 | `3ff843f87449` | -0.641 ns | 93.976 MHz | 1 / 0 |
| E3 | `226b0113cf0b` | +0.267 ns | 102.785 MHz | 0 / 0 |

## 2a. Stock-gateware soak baseline (A3, 2026-12-08 13:33 PST)

A3 gateware (November stock rebuild `f50477c9`), soak H probe
`pi_dom1_soak_probe_H.z64` (sha `2f1161c6`), 32 MiB config read, capture
`/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/20261208T213311Z_S`
(verdict PASS):

| lat | pwd | pgs | rls | MB/s | bad words |
|---|---|---|---|---|---|
| 5 | 5 | 15 | 1 | 14.752 | 0 (control) |
| 5 | 4 | 15 | 0 | 19.303 | 0 |
| 5 | 3 | 15 | 0 | 22.862 | 42,817 |
| 3 | 4 | 15 | 0 | 19.305 | 2 |
| 4 | 4 | 15 | 0 | 19.302 | 0 |

pgs is neutral down to 8; pwd 3 buys +18% bandwidth but corrupts every DMA on
stock. That is the margin E3's early output select is meant to recover.

Demo baselines on the same A3 gateware (Pebble d3-sr, 160 tokens, 5 prompts):
PWD4 production ROM `b7f60615` -> `ms_per_token=974.195` (pi_busy_hi 982.576 ms),
receipt `benchmarks/n64/pebble25_demo/runs/pwd4_a3_stock_20261208`; PWD3 ROM
`816ac0d2` -> `PEBBLE_FAIL stage=model_init`, receipt
`runs/pwd3_a3_stock_20261208`. PWD3 needs the E3 margin to even load the pack.

## 2b. Correction (2026-12-08 15:26 PST): every December build is dead, RTL or not

| build | base | RTL change | JED | PAR setup/hold | boot |
|---|---|---|---|---|---|
| A3 | Nov `src_stock` | none, built Nov 10 | `f50477c9` | +0.201 / +0.135 | **boots** (13:04, 14:23, 14:35) |
| A2 | v2.20.2 tag | none (tag SERV) | `8354a0b0` | +0.281 / +0.135 | fails |
| B | Nov `src_stock` | E3 hunk | `f3b82f65` | +0.267 / +0.137 | fails |
| C1 | Nov `src_stock` | MEM/FIFO term only | `0b8613fa` | +0.266 / +0.135 | fails (`CIC Unavailable`, PI 0) |
| C2 | Nov `src_stock` | REG term only | `dddac54e` | — | fails (`CIC Unavailable`, PI `0x1FFF000C`) |
| C3 | Nov `src_stock` | **none** — only three `(* keep *)` wires + assigns, output select stock | `0f3e2f9f` | +0.118 / +0.140 | **fails** (`CIC Unavailable`, PI 0) |

C3 is functionally a no-op and still dead, so the December build output does not
boot regardless of the PI hunk. Every per-variant conclusion from today (A, A2,
B, C1, C2) is confounded by this. The recorded build inputs and options are
identical between the November build and C3 (`run_options.txt`,
`_CMD_COMPILER.CML`, `_cmd._cml` diff clean, same Diamond 3.13.0.56.2), so the
difference is in the tool run itself, not the source list or options.

Two live candidates, both cheap to test:
1. **Seed/placement selection.** All December builds ran 32-seed PAR sweeps under
   two or three concurrent containers; the November build ran alone. If the flow
   keeps the first-completed best-slack seed, host load changes the JED. External
   PI timing is not constrained in the LPF, so a different but internally-faster
   placement can be dead at the pins.
2. **RTL text.** The Nov `n64_pi.sv` and the patched copies differ in line endings
   (the patched file came from `early_e3`); everything else is identical.

Test in flight: `srcstock_clean` — pristine `src_stock` RTL, no edits, built
alone. If its JED is byte-identical to `f50477c9` the flow is reproducible and
the fence text is the variable; if it differs and is dead, the flow/seed is the
variable and builds must run alone (or pin the November seed).

## 2c. Root cause found (2026-12-08 16:10 PST): the build trees had no `sw/`

`srcstock_clean` (pristine RTL, built alone) is also dead (`166d936e`, CIC
`Unavailable`, PI 0), which rules out both candidates above.

`fw/rtl/n64/n64_cic.sv:163` loads the CIC algorithm ROM from a path relative to
the project working directory:

    $readmemh("../../../sw/cic/build/cic.mem", ram);

The official `build.sh fpga` mounts the **whole repository** at `/workdir` and
runs `build_cic` first (producing `sw/cic/build/cic.mem`) before the FPGA
project. Every December build tree here was a copy of `fw/` only, mounted as
`/workdir`, so the file did not exist:

- November Synplify log: `Opening data file ../../../sw/cic/build/cic.mem from directory /workdir/fw/project/lcmxo2/../../../sw/cic/build`
- December Synplify log: `@W: CG371 :"/workdir/fw/rtl/n64/n64_cic.sv":163:8|Cannot find data file ../../../sw/cic/build/cic.mem for task $readmemh`

The CIC ROM then synthesizes to zeros. The N64 never completes the CIC
handshake, so it never starts IPL3: exactly the `CIC Unavailable` / `PI I/O 0`
dead signature. Netlist evidence: the November EDIF carries 160 `INITVAL`
memory properties (53 distinct values, real data); the December EDIF carries 96,
all zero.

So **every December build result is void**, including the A2 "tag SERV" and B
"PI hunk" conclusions. Builds from now on mount the complete tree
(`fw/` **and** `sw/`); the CIC ROM file lives at `<tree>/sw/cic/build/cic.mem`.

Netlist check on the rebuilt E3 (`e3fix`, built 16:05 with the complete tree):
the Synplify log opens `.../sw/cic/build/cic.mem`, and the EDIF carries the
same 160 `INITVAL` properties (53 distinct values, identical multiset) as the
booting November build. The only logical change is the E3 PI hunk; the rest of
the EDIF diff is Synplify's generated-name churn caused by the added mux.

## 3. Steps (one flash per step, stop at first failure)

Every step: build package from the JED with the stock MCU (`0x8000`) and
bootloader (`0x1E0000`) chunks from the `a18e37fa` backup (no primer, same
recipe as the E3 package), `sc64deployer firmware update` under the SC64 lock,
`info`, upload park ROM, cycle, capture `info` (CIC step, PI I/O). Stock restore
is ready between steps.

Boot-test rig (fixed 2026-12-08 14:23 PST): the cart has **no SD card**
(`SD card status: Not initialized`), so a staged ROM lives in cart SDRAM only.
`upload --reboot` cannot restart the N64 from the SC64 bootloader, and a mains
cycle after a plain `Bootloader -> ROM` upload can land in the SC64 bootloader
menu (`PI I/O 0x1FFF0000 4 bytes`, CIC `Compare algorithm`, no guest lines) —
that state is *not* a gateware failure. Reliable sequence used from now on:
`upload --direct park.z64` (direct mode), listener attached (`listen_boot.py`),
then `n64-plug cycle 8`; expect `[Debug]: Started`, `Wrote WxH pixels`,
`T64STATUS,SCREEN,phase=BOOT` then `phase=IDLE`. A dead image instead shows CIC
`Unavailable` with `PI I/O 0x00000000` (no IPL3) or `0x1FFF000C` (bootloader
started, no CIC).

| step | image | purpose | state |
|---|---|---|---|
| A | stock RTL rebuild `e3e701d5` (main base) | proves the container/flow/package path boots with stock RTL | **fails** (black, CIC `Unavailable`) — wrong base |
| A0 | C0 profiler `f83e6862` (Nov, v2.20.2-matching) | control: cart/USB/video path today | **boots** 12:26 PST, guest USB + 320x64 frame buffer |
| A1 | A2 = v2.20.2-tag stock `8354a0b0` | test the tag base | **fails** 12:42 PST, CIC `Unavailable` |
| A3 | Nov stock rebuild `f50477c9` | find a booting base | **boots** 13:04 PST; reconfirmed 14:23:44 with the fixed rig |
| B | E3 on Nov base (`srcstock_e3`, JED `f3b82f65`, +0.267/+0.137 ns) | clean one-variable test of the single hunk | **fails** 13:57 PST: CIC `Unavailable`, `PI I/O 0x00000000`, no guest lines, two cycles |
| C1 | Nov base + FIFO-data early select only (`c1_fifo`, `0b8613fa`) | isolate the MEM-port term | **fails**; void (no `sw/`) |
| C2 | Nov base + register-read early select only (`c2_reg`, `dddac54e`) | isolate the REG-port term | **fails**; void (no `sw/`) |
| C3 | Nov base + keep fences only, stock output select (`c3_fence`, `0f3e2f9f`) | no-op control | **fails**; void (no `sw/`) |
| C4 | pristine Nov RTL, solo build (`srcstock_clean`, `166d936e`) | flow reproducibility control | **fails**; void (no `sw/`) |
| E3f | E3 hunk on complete Nov tree (`e3fix`, `ceea59df`, +0.267/+0.137 ns) | the real E3 test | **boots** 16:40 PST: `phase=BOOT` then `IDLE`, 320x240, CIC `Compare algorithm` |

### Outcome

B, C1, C2, C3 and C4 were all dead because their trees had no `sw/`, not because
of the PI hunk (section 2c). With the complete tree the E3 hunk boots cleanly.

Measured on E3fix (`ceea59df`):

- Soak H (32 MiB per config, 21 configs, all 0 bad words), capture
  `20261209T004559Z_S`: `(5,3,15,0)` = **22.862 MB/s, 0 bad** (stock: same rate,
  42,817 bad); `(5,4,15,0)` = 19.304 MB/s clean; `(5,5,15,1)` control 14.753;
  `pgs` 15 down to 4 clean at 19.3 -> 17.6 MB/s.
- Pebble d3-sr demos (pack `ece91cd7`): PWD3 `816ac0d2` = **924.606 ms/token**
  (`pi_ms_per_token` 0.677, `rsp_ms_per_token` 100.698), complete, 510 rows,
  no fail rows (`runs/pwd3_e3_20261208`). On stock it dies at `model_init`.
  PWD4 `b7f60615` = 974.235 ms/token (`pi_ms` 0.876), unchanged against the
  974.195 stock baseline (`runs/pwd4_e3_20261208`).
- PWD3 repeat on the same ROM `816ac0d2` (`runs/pwd3_e3_20261208b`, started
  02:41Z, complete): **924.608 ms/token** (`pi_ms` 0.676, `rsp_ms` 100.697),
  within 0.002 ms of run 1. The E3 + `(5,3,15,0)` path is reproducible at
  **1.08 tok/s**; the device build id is `s3y10-d3-sr`, i.e. the production
  recipe with the PI-latency knob at 3. Adopting `(5,3,15,0)` as the shipping
  default needs the E3 gateware: on stock the same config shows 42,817 bad
  words in soak H and PWD3 dies at `model_init`.
- PWD floor: `(5,2,15,0)` fails on E3fix, and it fails *completely*: every word
  of the 32 MiB readback is wrong (8,388,608 of 8,388,608) at 64 KiB, 4 KiB and
  256 KiB DMAs and with a shifted start (+2 words), while `(5,3,15,0)` stays 0
  bad in the same run. That is a structural timing violation, not a marginal
  sample window — one pulse cycle less than PWD 3 changes the read into
  garbage, so no latency/RLS tweak recovers it. PWD 3 is the minimum the cart
  reads correctly (22.86 MB/s, ~98% of the `lat+pwd` pulse limit: measured 4.1
  PI clocks/word vs 4.0 theoretical). Capture `20261209T051124Z_S` (set P; the
  runner verifier says "unexpected set P" only because its expected-config
  table predates the new set). Correction: the first pass read truncated log
  fields as "83 / 8 / 838,860" bad words; those were the leading digits of
  8,388,608.
- PWD-3 soak re-run on the adopted flash before the production build: capture
  `20261209T050710Z_S`, PASS, `(5,3,15,0)` 0 bad at 22.86 MB/s, all 21 configs
  clean.

Rules that still hold:

- Builds always mount the complete tree (`fw/` + `sw/`), or run
  `build.sh fpga`, so `<tree>/sw/cic/build/cic.mem` resolves.
- The boot-test rig sequence in section 3 is the only reliable one.
- Any future gateware build uses the November `src_stock` base.

## 4. Receipts

- E3 flash: `/Volumes/NVM/Tensor64-Private/working/sc64-e3-flash-20261208/` (`flash_e3.log`, `e3_pkg.bin`)
- Restore: same dir, `restore_stock.log` (11:01–11:06 PST)
- Step A: `/Volumes/NVM/Tensor64-Private/working/sc64-bisect-20261208/` (`A_pkg.bin` `e98b68af`, `A_stock_rebuild.jed` `e3e701d5`, `flash_step_A.log`)
- A3 control receipts (fixed rig): `boot_A3ctl2_20261208T222821Z/` (boot 14:23:44), `probe2/` (boot 14:35:38); both `phase=BOOT` then `IDLE`, 320x240
- B (E3 on Nov base): `E3v2.log`, `E3v2_pkg.bin` `54d09e47`, `e3_run/`
- Isolation trees: `gateware-pi5-20261208/{srcstock_e3,c1_fifo,c2_reg,c3_fence}`; boot harness `sc64-bisect-20261208/boottest_variant.py`
- Clean solo rebuild (dead, `166d936e`): `gateware-pi5-20261208/srcstock_clean`, boot `boot_CLEAN1_20261208T235248Z`
- Root-cause evidence: `src_stock/fw/project/lcmxo2/impl1/sc64_impl1.srf` (`Opening data file .../sw/cic/build/cic.mem`) vs `srcstock_clean/.../sc64_impl1.srf` (`@W: CG371 ... Cannot find data file`); INITVAL counts 160 vs 96
- E3 rebuilt on the complete tree: `gateware-pi5-20261208/e3fix` (whole `src_stock` + E3 `n64_pi.sv` sha `49a5dc22`, incl. `sw/cic/build/cic.mem`); JED `ceea59df`
- E3fix boot: `boot_E3fix_20261209T003515Z` (16:40 PST, PASS); updater package `sc64-bisect-20261208/E3fix_pkg.bin` `d7282438`, `E3fix.log`
- E3fix soak H: `pi_timing_sweep_probe/captures/20261209T004559Z_S` (PASS)
- E3fix demos: `pebble25_demo/runs/pwd3_e3_20261208` (924.606 ms/token), `pebble25_demo/runs/pwd4_e3_20261208` (974.235 ms/token), repeat `runs/pwd3_e3_20261208b` (924.608 ms/token, ROM `816ac0d2`)
- Soak H stock capture: `pi_timing_sweep_probe/captures/20261208T213311Z_S`; demo baselines `pebble25_demo/runs/{pwd4_a3_stock_20261208,pwd3_a3_stock_20261208}`
- Build trees: `/Volumes/NVM/Tensor64-Private/working/sc64_fpga_profiler_v1/gateware-pi5-20261208/{stock,early_e,early_e2,early_e3}`
- Patches: `docs/research_notes/2026-12-08_sc64_variant_e_patches/`
