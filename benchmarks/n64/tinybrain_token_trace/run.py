"""Trace exactly one normal b18 decode step in the ordinary-SD answer."""
import argparse
from pathlib import Path
import subprocess
import types

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
WITNESS = "577cca1e832a8d72141f7cb28d390e8fda3ad7d5"
NAME = "tinybrain_token_trace"
BUILD = "tbtp28"
PREFIX = "TBTP"
MAC = "/Volumes/NVM/T64-build/tinybrain-token-trace-20261228"


def witness():
    path = N64 / "tinybrain_sd_trace/run.py"
    src = subprocess.check_output(
        ["git", "show", f"{WITNESS}:benchmarks/n64/tinybrain_sd_trace/run.py"],
        cwd=HERE, text=True,
    )
    m = types.ModuleType("trace_donor")
    m.__file__ = str(path)
    exec(compile(src, str(path), "exec"), m.__dict__)
    return m


def instrument_core(src, donor, edit):
    # Share the exact three projection stamp sites, and omit the .382
    # first-layer early return and test-only output comparison.
    split = "static int forward(const int *ids, int count, int predict) {"
    before, after = src.split(split, 1)
    hooked = donor.core(src, edit).split("#ifdef TB_N64\nstatic bool trace_first_layer;", 1)[0]
    if hooked == before or hooked.count("tb_trace_consume(") != 6:
        raise ValueError("Unexpected projection stamp injection")
    src = hooked + split + after
    src = edit(src, split, "extern void tb_token_phase(unsigned, unsigned, bool);\n" + split)
    for original, replacement in (
        ("        for (int i = 0; i < n; ++i)\n            if (embed(ids[i], tile[i].residual)) return -1;",
         """        tb_token_phase(0, 0, false);
        for (int i = 0; i < n; ++i)
            if (embed(ids[i], tile[i].residual)) return -1;
        tb_token_phase(0, 0, true);"""),
        ("            if (attention_rows(i, n, first)) return -1;",
         """            tb_token_phase(1, i, false);
            if (attention_rows(i, n, first)) return -1;
            tb_token_phase(1, i, true);"""),
        ("            if (mix(i, n-first)) return -1;",
         """            tb_token_phase(2, i, false);
            if (mix(i, n-first)) return -1;
            tb_token_phase(2, i, true);"""),
        ("    if (norm(final_norm, 1)) return -1;",
         "    tb_token_phase(3, 12, false);\n    if (norm(final_norm, 1)) return -1;"),
        ("    return project(table, D, TB_VOCAB, &scan, 1);",
         """    int winner = project(table, D, TB_VOCAB, &scan, 1);
    tb_token_phase(3, 12, true);
    return winner;"""),
    ):
        src = edit(src, original, replacement)
    return src


def instrument_answer(src, donor, edit):
    old = donor.pinned("lease.inc")
    instrumented = donor.lease(old, edit).replace("trace_serial", "TB_SERIAL")
    instrumented = edit(instrumented, "        const int rc = __real_cart_card_rd_dram(dst, lba, n);",
                        """        struct trace_request *r = trace_request(dst, lba, n, 0, 0);
        trace_stamp(r, SDK_LO);
        const int rc = __real_cart_card_rd_dram(dst, lba, n);
        if (r) r->pi_result = rc;
        trace_stamp(r, SDK_HI);
        if (!rc && direct) trace_bind(landing, r);""")
    src = edit(src, old, instrumented)
    src = edit(src, "static bool stock_pi_busy(void)",
               (HERE / "record.inc").read_text() + "\nstatic bool stock_pi_busy(void)")
    src = edit(src, "    return (*PI_STATUS & 3u) != 0;",
               """    const bool busy = (*PI_STATUS & 3u) != 0;
    if (!busy && trace_live_pi) trace_stamp(trace_live_pi, PI_IDLE);
    return busy;""")
    src = edit(src, "    dma_read_raw_async(dst, cart, bytes);",
               """    trace_stamp(trace_pending_pi, PI_LO);
    dma_read_raw_async(dst, cart, bytes);
    trace_stamp(trace_pending_pi, PI_HI);
    trace_live_pi = trace_pending_pi;
    trace_pending_pi = NULL;""")
    src = edit(src, "            c->id = tb_step(choices[i - 1].id);", """
            if (i == 1) {
                trace_input = choices[i - 1].id;
                trace_polls_sd = stats.sd_poll;
                trace_polls_pi = stats.pi_poll;
                trace_progress = stats.work;
                trace_tail = stats.tail;
                tracing = true;
                trace_lo = tick();
            }
            c->id = tb_step(choices[i - 1].id);
            if (i == 1) {
                trace_hi = tick();
                tracing = false;
                trace_output = c->id;
                trace_polls_sd = stats.sd_poll - trace_polls_sd;
                trace_polls_pi = stats.pi_poll - trace_polls_pi;
                trace_progress = stats.work - trace_progress;
                trace_tail = stats.tail - trace_tail;
            }""")
    src = edit(src, "    const bool transport_ok = !fault && !denied;",
               (HERE / "receipt.inc").read_text() +
               "    const bool transport_ok = !fault && !denied && (unsupported || trace_complete());")
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check-source", "host", "build", "ares"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    donor = witness()
    base = donor.donor()
    if args.action == "host":
        if args.output is None:
            parser.error("host requires --output")
        base.host(base.environment(0x02000000), args.output, False)
        subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        str(HERE / "test.c"), "-o", str(args.output)], check=True)
        try:
            subprocess.run([str(args.output.resolve())], check=True)
        finally:
            args.output.unlink(missing_ok=True)
        return
    base.NAME, base.BUILD, base.PREFIX, base.MAC = NAME, BUILD, PREFIX, MAC
    env = base.environment(0x02000000)
    source, units = env["variant"], env["UNITS"]

    def variant(unit):
        src = source(unit)
        if unit == units["answer.o"]:
            return instrument_answer(src, donor, base.once)
        if unit == units["tinybrain.o"]:
            return instrument_core(src, donor, base.once)
        return src

    env["variant"] = variant
    if args.action == "check-source":
        for unit in units.values():
            variant(unit)
    else:
        env[args.action]()


if __name__ == "__main__":
    main()
