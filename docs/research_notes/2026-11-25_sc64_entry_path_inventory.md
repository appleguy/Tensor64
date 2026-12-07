# SC64 hardware entry-path inventory & dry-run classification

Bead: b-fqvur.2 (parent b-fqvur P0) · gc-l7d3 · read-only audit, no hardware access
Repo: /Volumes/NVM/Repositories/Tensor64 @ `822695c0` (main) · audited 2026-11-28
Scope: every host-side path that can enter the physical SummerCart64 (SC64), classified
offline-safe / read-only hardware / mutating hardware, with the console-hold gate state and a
proposed guard insertion point per path. Companion to b-fqvur.1 (the central console hold).

## 0. The guard (what "gated" means below)

The owner console hold is a single fail-closed record read by the hardware entry points
themselves, not by each script:

- `scripts/sc64_hold.py:64 require_console_hold(action)` — raises `SC64HoldError` unless the
  hold has been released by an owner-confirmed power cycle. Fail-closed: a missing/unreadable
  record reads as **held** (`hold_state` :42). Record: `/Volumes/NVM/Tensor64-Private/state/sc64-console-hold.json`.
- `release_hold` :94 requires `--power-cycle-confirmed` **and** `--approver` (owner). `set_hold` :106 re-asserts.
- Current state at audit time: **released** (`active:false`, released 2026-11-26 by Scott Goodson
  for the b-join2 Pebble demo). Hardware paths are therefore currently *open* — this note is
  still read-only and touched no hardware.

The hold is enforced today at exactly six call sites:

| Gate call site | file:line | gates |
|---|---|---|
| `sc64_session()` | `scripts/sc64_lock.py:685` | every `sc64_session` hardware session |
| `sc64_serial_port()` | `scripts/sc64_lock.py:100` | serial-port discovery |
| `check_sc64_device()` | `scripts/sc64_lock.py:111` | pre-flight ping/identify |
| `RawSC64Serial.__init__` | `scripts/sc64_live.py:133` | raw AUX serial framing |
| `require_sc64_port_free()` | `scripts/sc64_physical_harness.py:82` | harness port check |
| `sd_rows_card` usb modes | `benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py:335` | SD-over-USB (incl. `--dry-run`) |

`acquire_sc64_lock()` (`sc64_lock.py:539`) takes the flock + fleet lease/reservation but does
**not** check the hold — the lock and the hold are independent mechanisms. A path that only
takes the lock (not the hold) can still enter hardware while the hold is active.

Classification key: **OFF** = offline-safe (no device), **RO** = read-only hardware (opens/
queries the device, no state change), **MUT** = mutating hardware (writes ROM/SD/reset/park).

## 1. Session gate — primary entry (MUT, gated)

- `scripts/sc64_lock.py:671 sc64_session(action, ...)` — master context manager. Guarded at :685.
  Acquires lock (:712), pre-flight `check_sc64_device` (:719), yields `SC64Session`, and on exit
  `teardown_console` → `park_console` (ROM upload + reboot) :780-789. **MUT**.
  **72 callers** across `scripts/` and `codesign/binding_chain_750/lever*/` (all inherit the :685 gate).
  - `SC64Session` :301 — `ping` :323, `reboot` :333, `identify` :343 all shell to
    `sc64_aux_control.py` (RO/MUT).
  - `park_console()` :206 — deployer `upload --reboot` of the idle ROM + optional `dump` readback. **MUT** (ROM load).
  - `teardown_console()` :284 — park/reboot wrapper. **MUT**.
  - `_aux_reboot()` :161 — legacy bounded AUX reboot. **MUT**.
  - `check_sc64_device()` :109 (gated :111) — lsof + AUX ping/identify. **RO**.
  - `sc64_serial_port()` :98 (gated :100) — globs `/dev/cu.usbserial-SC64*`. **OFF** (gated anyway).
  - Guard already correct. No change proposed.

## 2. Raw AUX serial transport (MUT/RO, gated)

- `scripts/sc64_live.py:129 class RawSC64Serial` — 115200 8N1 framing. Guarded :133.
  - `resync()` :169 — DTR up/down + flush. **MUT** (modem control).
  - `aux(value)` :263 — writes `CMDX`+u32 (AUX_WRITE). **MUT**.
  - `next_aux_packet` :252, `_frame` :214 — read framing. **RO**.
  - Used by `cmd_aux` :1180, `cmd_diagnose` :1216, `cmd_watchdog` :1265, `cmd_count_calibrate` :1102
    (all gated via :133). Guard already correct.

## 3. Low-level AUX CLI (MUT/RO, **partially ungated — gap G1**)

- `scripts/sc64_aux_control.py:137 main()` — opens the serial port directly `os.open` :158 and sends
  `identify/arm/ping/halt/reboot/sc64-reboot/t6rb`. `reset_link()` :72 (DTR framing reset, **MUT**).
  - Gate: takes the lock :149-151 **only if** not `--no-lock` and `T64_SC64_LOCK_HELD != 1`.
  - **Does not call `require_console_hold`.** In normal use it is invoked from inside a gated
    `sc64_session` (which sets `T64_SC64_LOCK_HELD=1` and already passed :685), so it is safe.
  - **GAP G1:** a standalone `python3 scripts/sc64_aux_control.py reboot --no-lock` (or any command
    with `T64_SC64_LOCK_HELD=1` in the env) opens the port and issues reboot/halt **with no hold check**.
  - **Proposed guard:** add `require_console_hold(f"aux:{args.command}")` in `main()` immediately
    before `os.open` :158, independent of lock/`--no-lock` state.

## 4. SC64SD — SD card over USB ("SC64SD init" + "USB bank ops")

- `benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py:90 class SC64SD` — raw 512 B sectors over the
  SC64 USB protocol (`i` SD_CARD_OP, `s`/`S` SD_READ/WRITE, `m`/`M` SDRAM).
  - `__init__` :92 — `op(1)` SD **init** :96; on "Locked" (result 30) sends `CMDR` STATE_RESET :101 and
    retries — so **SD init can reset cart state**. **MUT**.
  - `read()` :133 — SD_READ. **RO**. `write()` :148 — SD_WRITE. **MUT**.
  - `capacity_sectors()` :124 — reads CSD/CID. **RO**. `close()` :159 — deinit `op(0)` (releases N64 SD lock). state change.
- Entry: `main()` :303, modes `usb`/`usb-bank`/`usb-monad` :325.
  - Guarded :335 `require_console_hold(f"sd_rows_card:{a.mode}")` (explicitly **including `--dry-run`**),
    then `sc64_session` :339 → `RawSC64Serial` :347 → `SC64SD` :348.
  - `usb_rows` :166 / `usb_bank` :200 / `usb_monad_bank` :269: `write = not a.dry_run` :353-357.
    `--yes` → **MUT** (sector writes); `--dry-run` → **RO** (reads target + guard sectors only).
  - **This is the one `--dry-run` that enters hardware** (see §7). Guard already correct (hold stops it).

## 5. Deployer `sc64deployer` (ROM load / dump / reset / sd / firmware)

Binary: `dist/summercart64_payload/host-tools/sc64deployer` (no in-repo source). Subcommands used:
`list`, `info`, `upload`, `dump`, `download`, `reset`, `sd ls|stat|mkdir|upload|download`, `firmware`.

- `scripts/sc64_live.py:676 deployer_cmd()` — wraps the deployer. `upload` patches+uploads a workload
  ROM (ROM load, **MUT**); `info`/`dump`/`download` (**RO**); `reset` (**MUT**). Only repo `guard()`
  :567 (a git-pin/provenance check, **not** the console hold) + the lock in `main()`.
- `scripts/sc64_live.py:1634 main()` — takes `acquire_sc64_lock` :1638 only; **no `require_console_hold`**.

**GAP G2 (the main finding):** the deployer-based CLI subcommands enter hardware **without the
console-hold gate** — only the lock protects them:

| subcommand | handler | deployer op | class | hold gate? |
|---|---|---|---|---|
| `status` | `cmd_status` :924 | `info` | RO | **no** |
| `upload` | `cmd_upload` :932 | `upload [--reboot]` | MUT (ROM load) | **no** |
| `capture` | `cmd_capture` :967 | `download`/`info` | RO | **no** |
| `debug` | `cmd_debug` :979 | `debug` | RO | **no** |
| `cart-reset` | `cmd_cart_reset` :1471 | `reset` | MUT | **no** (only `--confirm`) |
| `list`/port discovery | `deployer_list` :636 / `choose_port` :652 / `discover_ports` :644 | `list` | RO | **no** |

So `sc64_live.py upload` / `cart-reset` / `status` can load a ROM, reset the cart, or query the
device while the owner hold is active (lock free). This contradicts the "a new script cannot forget
the gate" intent in `sc64_hold.py:2-6`.
- **Proposed guard (single point):** add `require_console_hold(args.command)` in `main()` :1634
  before `acquire_sc64_lock` :1638 — gates every `sc64_live.py` subcommand uniformly (deployer and
  raw-serial alike). Fallback: add it inside `deployer_cmd` :676 and `deployer_list` :636.

Other gated deployer callers (safe — inside `sc64_session`):
- `scripts/falcon_w8_sd_fat_bank.py:35 sd()` — deployer `sd …` (SD card FAT ops, RO/MUT); `--deployer-reset`
  :69-70 (deployer `reset`, **MUT**). All inside `sc64_session` :60 (gated).
- `scripts/sc64_lock.py:206 park_console()` — deployer `upload --reboot`/`dump` (inside session).
- `scripts/sc64_physical_harness.py:93 deployer_argv()` / `cmd_upload` :425 / `cmd_capture` :508 —
  gated by `require_sc64_port_free` :82 + session.

## 6. Physical probe runners (all MUT/RO, gated via sc64_session)

72 `sc64_session(` call sites; every one inherits the :685 hold gate. Representative:
`run_heldout_{x5_v4,x5_v5,x5_v6,x5_pingpong_v1..v3,moe_v3}_physical.py`, `run_pi_timing_{sweep,v2_warm,v2_write}_physical.py`,
`run_rdram_probe_physical.py` (:2151,:3327), `run_sd_streaming_probe_physical.py` (:504,:633),
`run_engram_microbench_physical.py`, `grab_console_screens.py` (:69,:77, RO capture),
`step0_console_sanity.py`, `test_crash_recovery_physical.py`, `test_hang_recovery_physical.py`,
`sc64_console_reset.py`, and `codesign/binding_chain_750/lever{2..8,8-evidence}/run_*abba*.py`.
Class: mostly **MUT** (ROM upload + run + teardown reboot); `grab_console_screens`/capture variants are **RO**.
No change proposed (correctly gated).

## 7. Runner & `--dry-run` canary

- `ops/sabi-sc64/cmd/sc64-run` (deployed copy lives outside the repo under
  `/Volumes/NVM/Tensor64-Private/working/sabi-sc64-bin/`, launched by `org.tensor64.sabi-sc64.plist` —
  retired 2026-12-06; plist archived, service no longer launches).
  - `--dry-run` :277 → `run_dry_run()` :244 — HTTP canary service checks + `sc64_run_g3_pilot.py --check-build`.
    **OFF** (no upload, no console lock). ✓ correctly offline.
  - `preflight()` :182 — HTTP + lock + park-ROM-exists. **OFF**. ✓
  - Non-dry-run: `sc64_run_g3_pilot.py` :300 or `run_abba_physical.py --execute` :288 → hardware (**MUT**).
- `scripts/sc64_run_g3_pilot.py:53 run(build_only)` — `--check-build` returns at :87-91 before any console
  op ("no console operation"). **OFF**. ✓ Full path :92-98 → `run_sustained_physical.py` (**MUT**, gated).

### Where `--dry-run` still enters hardware — summary

| `--dry-run` site | enters hardware? | class | gated by hold? |
|---|---|---|---|
| `sd_rows_card.py` `usb/usb-bank/usb-monad --dry-run` :314 | **YES** — reads SD sectors over USB | RO | yes :335 (intended; documented :332-333) |
| `sc64-run --dry-run` :277 | no | OFF | n/a (offline) |
| `rom_readback_verify_v1.py --dry-run` :110 | no (file dump) | OFF | n/a |
| `convert_to_b1_q14_pack.py --dry-run` :151 | no (pack build) | OFF | n/a |
| `optimizer_pilot_postrun.py --dry-run` :7 | no (prints cmd) | OFF | n/a |

Only `sd_rows_card.py` usb `--dry-run` touches the console (read-only). Its offline substitutes are the
`image` / `usb-image` (file-backed) / `verify` modes. Everything else labelled `--dry-run` is genuinely offline.

## 8. Gaps & proposed guard insertions (action list)

1. **G1 — `sc64_aux_control.py` standalone bypass.** Add `require_console_hold(f"aux:{args.command}")`
   in `main()` before `os.open` :158 (independent of `--no-lock` / `T64_SC64_LOCK_HELD`).
2. **G2 — `sc64_live.py` deployer CLI ungated.** Add `require_console_hold(args.command)` in `main()`
   :1634 before `acquire_sc64_lock` :1638 (covers `status/upload/capture/debug/cart-reset` + port discovery).
3. Structural test already pins the six existing gates
   (`scripts/test_sc64_hold.py:149 test_every_entry_point_routes_through_the_guard`); extend it to assert
   the two new insertion points (G1, G2) so a future refactor cannot drop them.

No path was changed; this is inventory + proposed insertion points only.
