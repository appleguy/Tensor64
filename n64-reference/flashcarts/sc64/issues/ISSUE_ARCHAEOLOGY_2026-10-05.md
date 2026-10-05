# SummerCart64 Issue Archaeology — 2026-10-05

This file records high-value empirical observations from the official SummerCart64 issue tracker. These are **not** promoted to hardware facts; they are community/maintainer observations and debugging leads.

## Issue #66 — Paper Mario (PAL) random freeze

URL: https://github.com/Polprzewodnikowy/SummerCart64/issues/66

Firmware reported: v2.18.0.

Notable maintainer observations:

- The maintainer explicitly warned that loading one game and then another without a full power cycle can leave the N64 in a state that affects the next title.
- They gave a concrete historical example: Diddy Kong Racing, RESET, then F-Zero X had caused cross-title state problems before a fix.
- They considered SC64 SDRAM hardware failure a plausible cause and planned a more extensive SDRAM test.
- The maintainer later attached `sc64test.zip`, described as testing N64<->SC64 communication and including a "very thorough memory test."

Attachment:
https://github.com/Polprzewodnikowy/SummerCart64/files/15242224/sc64test.zip

Tensor64 relevance:
- full power-cycle state should be distinguished from RESET/relaunch state in benchmarks;
- the maintainer's test ROM is a high-value candidate for local preservation and inspection;
- repeated benchmark automation should record prior boot/relaunch path, not just firmware version.

## Issue #70 — Freezing / corrupted audio / RESET recovery failure

URL: https://github.com/Polprzewodnikowy/SummerCart64/issues/70

Reported behavior:
- games developed severe audio corruption and freezes;
- after the failure, pressing console RESET sometimes did not restore boot;
- user reported needing to eject/reinsert the cartridge to get back to the menu.

Maintainer/debugging observations:
- built-in power-on tests can be started by holding the rear SC64 button while switching console power on;
- one failing cart showed mismatch errors in the built-in test;
- the maintainer initially suspected SDRAM or console/cart electrical connection;
- power-supply margin was discussed because custom carts can draw more power than retail carts;
- later testing of the returned cart reportedly passed, leaving the exact root cause unresolved;
- PCB thickness/contact quality and console slot condition were also discussed.

Tensor64 relevance:
- RESET is not guaranteed to recover every observed failure mode;
- power/cold-boot state must be part of unattended-test design;
- built-in SC64 diagnostics should be catalogued and, if possible, automated;
- electrical/power/contact issues can masquerade as software timing failures.

## Evidence classification

- issue reporter behavior: **community physical-hardware observation**
- maintainer comments: **project-maintainer observation / troubleshooting guidance**
- speculation about SDRAM, power, PCB contact: **hypothesis until independently reproduced**
- `sc64test.zip`: **maintainer-provided test artifact; licensing/redistribution status still to verify**

## Follow-up queue

1. Download and hash `sc64test.zip` for private/local analysis.
2. Inspect the ROM/source if source is included.
3. Determine whether its communication/memory tests overlap Tensor64 PI/RDRAM sweeps.
4. Search issue history for later references to the same test ROM.
5. Search for built-in diagnostic implementation in firmware/boot logic.
6. Characterize RESET vs full power-cycle state on physical Tensor64 hardware.
