# Luna task v2: ROM 1a build + signed INT2 case (2026-10-19 16:50 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~45 min. This continues
`2026-10-19_luna_task_probe_rom1a_kernel_formats_v1.md` (read it and the receipt `2026-10-19_probe_rom1a_build_receipt_v1.md`, 74c077b).

## Changes vs v1
1. **Toolchain (unblock).** v1's "nothing under ~" was too strict. Read-only use of the existing toolchain is allowed:
   `N64_INST=/Users/tech/.local/share/n64-toolchain` (ROM 2 built with it, see `2026-10-19_probe_rom2_build_receipt_v1.md` line 114).
   Do not write, install or update anything under the home directory; build outputs go in the repo / NVM only.
2. **Add the signed INT2 case (the W1 frontier depends on it).** Same shapes (32x64 and 512x512), same activation columns:
   two's-complement INT2 weights in [-2,1] (or a symmetric {-1.5,-0.5,0.5,1.5} x scale code if the kernel design calls for it; state
   which), 4 weights per byte, one Q15 scale per 8-row x 64-column tile (mirror grouped INT4) , int64 host oracle, CRC32 expected
   outputs. Prediction (frozen, from `2026-10-19_rsp_cpu_ceiling_and_probe_plan_v1.md`): **145 MMAC/s [80% 80, 230]**; also predict
   ticks per case. Re-freeze `benchmarks/n64/probe_rom1a/manifest.json` with INT2 moved from `excluded` to `included` and commit the
   re-frozen predictions BEFORE building (separate commit, so the freeze precedes the ROM in history).
3. Build the ROM natively, record ROM sha256 + size, run the host oracle tests, and an Ares functional smoke if Ares is available
   (label Ares output functional-only; no timing claims). No console or SummerCart64 access (the Co-design Lead runs HIL).
4. Update the receipt (v2 file `2026-10-19_probe_rom1a_build_receipt_v2.md`): build command, toolchain path (read-only), ROM sha256,
   frozen prediction table incl. INT2, verifier usage, and the exact HIL run command for `scripts/run_probe_rom1a*` under the SC64 lock.

## Finish
Tests pass, commit on main (scripts/check_upstream_main_only.sh first; pull --rebase if origin moved; never touch other agents' dirty
files), write the zd result.json with the commits, ROM path + sha256 and a <=1200-char summary.
