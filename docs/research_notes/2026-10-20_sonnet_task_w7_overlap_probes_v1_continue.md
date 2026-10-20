# Sonnet task (continuation): W7 overlap probe ROMs (2026-10-20 08:0x PDT)

From `t64-codesign`. The first worker (zd 20261020-074601-9cf1) drafted sources, wrote its cursor at the context limit, and its
automatic relaunch failed (bad argv), so you continue its work. Read, in order: the task
`docs/research_notes/2026-10-20_sonnet_task_w7_overlap_probes_v1.md` including its **Amendment 08:0x** (P3 now keeps a ~1/32
CPU share; the uniform 32-row design becomes the extra case `p3_cpu_rows32`), then the worker cursor
`docs/research_notes/2026-10-20_w7_overlap_worker_cursor_v1.md` (design decisions + ordered remaining steps). The drafted sources
in `benchmarks/n64/w7_overlap_v1/` are untracked and untested; review them against the task before building on them.
All rules of the original task apply (build + host tests only; no console, cart, USB, serial or SD; do not touch sc64aux,
crash_recovery or hardware_telemetry; do not read `docs/research_notes/w6_round_20261020/`; explicit-pathspec commits).
Keep your own cursor updated in the same worker cursor file (append a dated section) so a later restart can resume.

Toolchain (08:1x, after zd 20261020-080355-0387 stopped on "N64_INST unset"): the native libdragon toolchain is
`/Users/tech/.local/share/n64-toolchain` (`bin/n64tool` present). Every existing builder passes it as `--n64-inst` (default in
`scripts/build_heldout_x5_pingpong_v3.py:336`) and sets `N64_INST`/`PATH` itself (`:411-414`); do the same. Do not install anything.
