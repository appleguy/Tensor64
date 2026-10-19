# Home directory migration (O-050), 2026-10-18

Tensor64 build, run and capture outputs that lived in the home directory were moved to `/Volumes/NVM/AI Coding Projects/Tensor64-work/` (n64build/, ares_runs/, tl/, physical-captures/), and scripts now default there (override with `T64_WORK`). The old-to-new path map, counts, sizes and hash verification are in `Tensor64-work/MOVED_FROM_HOME_20261018.md`. `~/Tensor64-physical-captures` was copied and verified but not deleted. Older docs and receipts that cite home paths are history and were not edited.
