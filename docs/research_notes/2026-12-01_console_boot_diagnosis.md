# Console boot diagnosis — 2026-12-01 (t64-lead)

Status: **INFRA-FAIL, not timing evidence.** The physical N64 on mac.local runs no
Tensor64 ROM today. No Pebble-25M or Q6 physical number exists yet; every Pebble
figure so far is SIM-PIPE or host-only.

## Setup (mac.local)
- SC64 `SCv2`, firmware v2.20.2, sc64deployer 2.20.2, port `ftdi://s:0x0403:0x6014:SC64A9NQ69`.
- Toolchain `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain` (libdragon).
- Liveness ROM `/tmp/t64hello/hello.c`: `debug_init_isviewer(); debug_init_usblog();`
  then `debugf` every 500 ms.
  - v1 (10 ticks then idle) SHA-256 `20394a9e3b145902949648b46e1f452e6e6665d6f2ea4c7e907b843114cee8ee`
  - v2 (prints forever) SHA-256 `d3b5635439da67d2aca387a6190d888080e7167a310e5d703342e9bcddfe74b9`
- Driver: `/tmp/pebble-run/arm-and-listen.py` (under `sc64_session` lock: upload, then `sc64deployer debug` listener).

## Runs (UTC)
| time | ROM | boot mode | console action | USB guest output | SC64 last PI I/O |
|---|---|---|---|---|---|
| 18:39:52 | hello v1 | Bootloader -> ROM | owner power-cycle | none (`[Debug]: Started` only) | 0x1FFFFEA0 read |
| 18:42:02 | hello v2 | ROM (direct) | owner power-cycle | none after >4 min | **0x10001140 read** |
| ~18:48 | hello v2 (still staged) | ROM (direct) | owner power-cycle #3 | none in 30 s listen 18:50:19-18:50:49Z | 0x10001140 read |

After run 2 (listener SIGKILLed so the lock teardown did not park):
`sc64deployer info` showed Boot mode `ROM (direct)`, CIC step `Compare algorithm`
(console powered and CIC handshake done), and `dump 0x20 32` showed the title
`T64 HELLO`. **The staged ROM and boot mode survive a console power cycle**
(the SC64 stays USB-powered).

## Reading
- A console power cycle boots the staged ROM. `sc64deployer upload` alone does not:
  it needs the running ROM to answer AUX Reboot, and nothing running answers it.
- In direct mode the CPU's last cart I/O is a read at ROM offset 0x1140: the ELF
  program-header area the libdragon IPL3 loader parses. After that there is no PI
  I/O at all: no `debug_init_usblog` SC64 register access, no USB bytes. So boot
  dies **between the IPL3 loader's ELF parse and `main()`**.
- The libdragon IPL3 places its stage-2 loader and the program in RDRAM, including
  the top of the detected 8 MiB. A fault in the upper RDRAM (Expansion Pak seating
  or contacts) or a cart-edge contact problem would fit. 2026-11-16 had the same
  symptom, and one owner power-cycle cleared it (`codesign/tick_e2e/RSP_PAIRING_PHYSICAL.md`).
  Three power cycles today did not.

**PARKED (owner 18:48Z):** no one is on site until the night of 2026-12-02. The next step needs hands at the console.

## Next (needs hands at the console; owner can only power-cycle remotely)
1. Reseat the Expansion Pak and the SC64 cart (power off), then one power cycle with hello v2 staged in direct mode.
2. If still dead: swap the Expansion Pak for the Jumper Pak (4 MiB) and retry. Hello needs no Expansion Pak.
3. SC64 self-test (`sc64deployer test`) to clear the cart's SDRAM. This overwrites the staged ROM, so run it last.
