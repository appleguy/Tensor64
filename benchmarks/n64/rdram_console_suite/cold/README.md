# Cold-cycle evidence harness

Historical sources from the December 11 console work are retained as
`.py.txt` files. They contain top-level hardware actions and local paths.
The first three came from revision `29befbe30`. The fourth came from the
separate isolation work. Source retention makes no new measurement claim.

- `run_chip2_cold_20261211.py.txt` — chip-2 `1/1/1/1` ladder profile.
- `run_pak_erest2_cold_20261211.py.txt` — Pak explicit-restore `1/2/2/2` write ROM.
- `run_pebble_cold_restore_20261211.py.txt` — known-good Pebble restore and boot.
- `run_pebble_isolation_restore_20261211.py.txt` — isolation-specific restore.

Each script stages with `sc64deployer upload --direct`, cold-cycles the console through
the Tuya plug (`n64-plug cycle 8`), captures the guest USB stream, and reads the
ROM back byte-for-byte. The paths, console serial and private output roots are
this unit's (`~/T64-build`, `/Volumes/Vault/Agentic/Tensor64`). Output directories are create-only. The RAS-write runner reads
through the trailing `AUX_IDLE` record; trimming at `DONE` makes the strict
verifier fail even when the guest result passed.
