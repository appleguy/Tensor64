# Variant-E early-output patches (2026-12-08)

Diffs of `fw/rtl/n64/n64_pi.sv` against the stock tree, one per build form.
All were routed with `diamondc build.tcl` (32-seed PAR) in the sc64env
container; see `Runtime/Seats/tensor64-lead/algo/gateware.md` §5.1 and §6.

| file | form | fmax | JED sha256 (first 12) |
|---|---|---|---|
| `early_e-n64_pi.patch` | published variant E: second mux in its own process | 97.116 MHz (3 setup errors) | `3154c5bbab02` |
| `early_e2-n64_pi.patch` | early forward merged into the FIFO controller process | 93.976 MHz (1 setup error) | `3ff843f87449` |
| `early_e3-n64_pi.patch` | E plus `(* keep *)` on the new select terms | 102.785 MHz (+0.267 ns, 0 errors) | `226b0113cf0b` |

Apply from the tree root with `patch -p0 < <file>` (paths are absolute to the
mac build root; use `-p6` or edit the header). The files are byte-preserving:
the upstream `n64_pi.sv` is CRLF.

`tb_sc64_pi_read_path_e2.sv` is the cycle-equivalence check for E2 against E on
the real 4-word FIFO (four back-to-back words, empty-FIFO stall/resolve,
register read). Run:

    iverilog -g2012 -s tb_sc64_pi_read_path_e2 -o /tmp/e2_tb \
      tb_sc64_pi_read_path_e2.sv <tree>/fw/rtl/n64/n64_pi_fifo.sv
    vvp /tmp/e2_tb

Expected: `PASS E2-EQUIV`.
