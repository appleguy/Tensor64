# Task (continuation 2): W7 overlap probe ROMs (2026-10-20 08:1x PDT)

From `t64-codesign`. Continuation 1 (zd 20261020-080633-c0ca, Codex Luna) added `test_w7_sched.c`,
`experiments/t64_quality/verify_w7_overlap_v1.py` and `test_w7_overlap_v1.py`, then returned "incomplete" after ~5 minutes
with no blocker. There is no blocker: the toolchain is `/Users/tech/.local/share/n64-toolchain` and every input exists.
Your job is to FINISH the work, not to report on it.

Read, in order: `docs/research_notes/2026-10-20_sonnet_task_w7_overlap_probes_v1.md` (including **Amendment 08:0x**),
`docs/research_notes/2026-10-20_sonnet_task_w7_overlap_probes_v1_continue.md` (rules + toolchain), then the worker cursor
`docs/research_notes/2026-10-20_w7_overlap_worker_cursor_v1.md` ("Key design decisions" and "Remaining work").

Do every remaining item of the worker cursor's "Remaining work" list (host_pipe_check.c; `scripts/build_w7_overlap_v1.py`;
`scripts/run_w7_overlap_v1_physical.py` written but NOT executed; verifier + tests; build ROM A and ROM B natively; receipt
`docs/research_notes/2026-10-20_w7_overlap_build_receipt_v1.md`; commit with explicit pathspecs; push main). Review continuation 1's
files against the task before relying on them.

Rules (unchanged): build + host tests only; no console, cart, USB, serial or SD; never run `scripts/run_*` or `scripts/sc64_*`;
do not touch `sc64aux`, `crash_recovery` or `hardware_telemetry` sources; do not read `docs/research_notes/w6_round_20261020/`;
commit only your own paths (`git commit -m ... -- <paths>`; the checkout has unrelated dirty files and other workers share the index).
Append a dated section to the worker cursor as you go.

Stop early only on a concrete blocker you cannot fix inside these rules; then return the exact failing command and its output.
"Not attempted" is not a blocker. Return: commits, ROM A/B sha256 (zhash), test output lines, receipt path.
