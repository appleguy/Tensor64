"""Stream the stock-timing two-page answer guest and its synthetic tests."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
STOCK = "fc5852975257ec97d375715e6c7967afa9101bbb"
INTEGRATED = "dfc134b88"
AHEAD = "567acc7bbe8250c926701b03107e32457cde8452"
MAC = "/Volumes/NVM/T64-build/tinybrain-answer-overlap-r3-20261228"
NAME = "tinybrain_answer_overlap"
BUILD = "tbao28"
PREFIX = "TBAO"


def blob(rev, path):
    return subprocess.check_output(
        ["git", "show", f"{rev}:benchmarks/n64/{path}"], cwd=HERE, text=True)


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one donor anchor: {old!r}")
    return source.replace(old, new, 1)


def configure():
    name = "tinybrain_answer_integrated/run.py"
    path = N64 / name
    if path.read_text() != blob(INTEGRATED, name):
        raise ValueError("Integrated generator changed")
    spec = importlib.util.spec_from_file_location("integrated_donor", path)
    donor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(donor)
    core, _, _, _, _ = donor.joined_source(True)
    core = once(core, "static uint8_t buffer[BAND + SECTOR] __attribute__((aligned(64)));",
                """static struct {
    uint8_t lo[64], data[BAND + SECTOR], hi[64];
} band_main __attribute__((aligned(64)));
#define buffer band_main.data""")
    core = once(core, "static unsigned projection_landing;",
                """static unsigned projection_landing;
bool tb_overlap_guards(bool init)
{
    uint8_t *const guards[] = {band_main.lo, band_main.hi, band_extra.lo, band_extra.hi};
    for (unsigned g = 0; g < sizeof guards / sizeof *guards; ++g)
        for (unsigned i = 0; i < 64; ++i) {
            const uint8_t sentinel = 0x59 ^ (g * 65 + i);
            if (init) guards[g][i] = sentinel;
            else if (guards[g][i] != sentinel) return false;
        }
    return true;
}
""")
    core = once(core, "next_offset, void *next_dst, size_t next_size);",
                "next_offset, void *next_dst, size_t next_size, unsigned edge);")
    core = once(core, "int cols, rows, type;\n};", "int cols, rows, type;\n    unsigned edge;\n};")
    core = once(core, "next_span - next_retained);",
                "next_span - next_retained, n < current.rows - base ? 0 : after.edge ? after.edge : 1);")
    core = once(core, "static int expert(const struct layer *l, int e, int count)",
                "static int expert(const struct layer *l, int e, int count, int successor)")
    core = once(core, "    return project_as(l->down + e * D * row_size(down, HIDDEN), HIDDEN, D, jobs, n, down);",
                """    const uint32_t down_offset = l->down + e * D * row_size(down, HIDDEN);
    if (successor < 0)
        return project_as(down_offset, HIDDEN, D, jobs, n, down);
    return project_as_chain(down_offset, HIDDEN, D, jobs, n, down,
        (struct projection){l->gate + successor * HIDDEN * row_size(BODY_TYPE, D),
                            D, HIDDEN, BODY_TYPE, 2});
""".rstrip())
    core = once(core, "    for (int e = 0; e < EXPERTS; ++e)\n        if (expert(l, e, count)) return -1;",
                """    uint32_t selected = 0;
    for (int t = 0; t < count; ++t)
        for (int r = 0; r < SELECTED; ++r)
            selected |= UINT32_C(1) << tile[t].ffn.ids[r];
    while (selected) {
        const int e = __builtin_ctz(selected);
        selected &= selected - 1;
        const int next = selected ? __builtin_ctz(selected) : -1;
        if (expert(l, e, count, next)) return -1;
    }""")
    return "#define TB_PROJECT_DUAL\n#define TB_PAIR_ACTIVE 1\n" + core


def hook():
    return blob(AHEAD, "tinybrain_answer_ahead/ahead.h") + """
extern bool tb_overlap_reader(int (*source)(uint32_t, void *, size_t));

int tb_project_dual(int (*source)(uint32_t, void *, size_t),
                    uint32_t offset, void *dst, size_t size,
                    uint32_t next_offset, void *next_dst, size_t next_size, unsigned edge)
{
    struct ahead_request a, b;
    extern int tb_overlap_offer(struct ahead_request, struct ahead_request, unsigned);
    if (!ready || !tb_overlap_reader(source) ||
        !ahead_map(disk.base, disk.bytes, offset, dst, size, &a) ||
        !ahead_map(disk.base, disk.bytes, next_offset, next_dst, next_size, &b))
        return 0;
    return tb_overlap_offer(a, b, edge);
}
"""


def answer(src, scratch, serial, name, build, prefix):
    target = (HERE / "target.inc").read_text().replace(
        "/* LEASE */", (HERE / "lease.inc").read_text())
    src = once(src, "int __wrap_cart_card_rd_dram(",
               f"#define TB_SCRATCH {scratch:#x}u\n#define TB_SERIAL {int(serial)}\n" +
               blob(AHEAD, "tinybrain_answer_ahead/ahead.h") + target +
               "\nint __wrap_cart_card_rd_dram(")
    src = once(src, "    unsupported = rc && !acquired && cart_type < 0;",
               "    unsupported = rc && !acquired && cart_type < 0;\n"
               "    scratch = TB_SCRATCH;\n    if (!rc) enable_transport();\n    if (fault) return -1;")
    src = once(src, "    int rc = __real_cart_exit();",
               "    int rc = idle_safe ? __real_cart_exit() : -1;")
    src = once(src, "    tb_sd_close();", "    transport_cleanup();\n    if (!idle_safe) {\n        restored = false;\n        return;\n    }\n    tb_sd_close();")
    src = once(src, "        reopen = cart_init();", "        reopen = idle_safe ? cart_init() : -1;")
    src = once(src, "static uint64_t start(", """
#ifdef TB_N64
bool tb_overlap_reader(int (*source)(uint32_t, void *, size_t))
{
    return source == read_model;
}
#endif

static uint64_t start(""")
    src = once(src, "    bool ok = restored && (unsupported",
               '#ifdef TB_N64\n' + (HERE / "receipt.inc").read_text() +
               '\n    restored = restored && idle_safe;\n'
               '#else\n    const bool transport_ok = true;\n#endif\n'
               '    bool ok = restored && transport_ok && (unsupported')
    src = once(src, '    bool ok = report(unsupported',
               '''    /* USB itself uses PI. An owner that did not retire cannot send a receipt. */
    if (!idle_safe)
        for (;;) wait_ms(1000);
    bool ok = report(unsupported''')
    return (src.replace("TBA,", prefix + ",").replace("TBAO,", prefix + ",")
            .replace("tbans28", build).replace('"tinybrain_answer"', f'"{name}"'))


def environment(scratch, serial=False):
    name, build, prefix, mac = (NAME, BUILD, PREFIX, MAC) if not serial else (
        "tinybrain_answer_serial", "tbaz28", "TBAZ",
        "/Volumes/NVM/T64-build/tinybrain-answer-serial-20261228")
    code = blob(STOCK, "tinybrain_answer/run.py").split('if __name__ == "__main__":')[0]
    rules = blob(STOCK, "tinybrain_answer/Makefile").replace("tinybrain_answer", name)
    rules = once(rules, '--wrap=debug_assert_func_f',
                 '--wrap=debug_assert_func_f --wrap=disk_write '
                 '--wrap=cart_card_wr_dram --wrap=cart_card_wr_cart')
    code = once(code, 'rules = (HERE / "Makefile").read_text()', f"rules = {rules!r}")
    code = once(code, 'data=source(unit)', 'data=variant(unit)')
    code = code.replace("tinybrain-answer-20261228", Path(mac).name)
    code = code.replace("tinybrain_answer.z64", f"{name}.z64")
    code = code.replace("build/tinybrain_answer.elf", f"build/{name}.elf")
    code = code.replace('"tinybrain_answer")', f'"{name}")').replace("TBA,", prefix + ",")
    env = {"__name__": "stock", "__file__": str(N64 / "tinybrain_answer/run.py")}
    exec(code, env)
    units, source = env["UNITS"], env["source"]
    core = configure()

    def variant(unit):
        if unit == units["answer.o"]:
            return answer(source(unit), scratch, serial, name, build, prefix)
        if unit == units["sc64aux.o"]:
            aux = source(unit)
            return once(aux, "    switch (message) {", """    extern bool tb_overlap_aux_can_handoff(void);
    if ((message == SC64_AUX_HALT || message == SC64_AUX_REBOOT ||
         message == T64_AUX_REBOOT_ALT) && !tb_overlap_aux_can_handoff())
        return;

    switch (message) {""")
        if unit == units["sd_reader.o"]:
            return once(source(unit), "    int rc = cart_card_rd_dram(dst, lba, sectors);",
                        "    extern int tb_answer_model_sectors(void *, uint32_t, uint32_t, bool);\n"
                        "    int rc = tb_answer_model_sectors(dst, lba, sectors, dst != disk.bounce);") + hook()
        return core if unit == units["tinybrain.o"] else source(unit)

    env["variant"] = variant
    return env


def host(env, output, serial):
    source = env["source"]
    units = env["UNITS"]
    stock = source(units["answer.o"])
    start = stock.index("static int read_model(")
    stop = stock.index("static uint64_t start(", start)
    wrapper = stock[start:stop].replace("#ifdef TB_N64", "#if 1")
    mock = (HERE / "test.inc").read_text()
    target = (HERE / "target.inc").read_text()
    aux = target[target.index("bool tb_overlap_aux_can_handoff(void)"):
                 target.index("int tb_answer_model_sectors(")]
    for key, value in (("LEASE", (HERE / "lease.inc").read_text()), ("AUX", aux),
                       ("READER", wrapper + """
bool tb_overlap_reader(int (*reader)(uint32_t, void *, size_t))
{
    return reader == read_model;
}
"""), ("HOOK", hook().split("extern bool tb_overlap_reader", 1)[1])):
        if key == "HOOK":
            value = "extern bool tb_overlap_reader" + value
        mock = once(mock, f"/* {key} */", value)
    code = (f"#define TB_V8\n#define TB_SERIAL {int(serial)}\n" + env["variant"](units["tinybrain.o"]) +
            source(N64 / "tinybrain/sectors.h") +
            blob(AHEAD, "tinybrain_answer_ahead/ahead.h") + mock +
            "\n#define initialized vocab_initialized\n" + source(units["vocab.o"]))
    try:
        subprocess.run(["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-Wno-missing-field-initializers",
                        "-ffp-contract=off", "-fno-fast-math", "-ffunction-sections",
                        "-Wl,-dead_strip", "-fsanitize=address,undefined",
                        "-fno-sanitize-recover=all", "-x", "c", "-", "-o", str(output)],
                       input=code, text=True, check=True)
        subprocess.run([str(output.resolve())], check=True)
    finally:
        output.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("host", "build", "ares"))
    ap.add_argument("--scratch", type=lambda x: int(x, 0), default=0,
                    help="explicitly assigned cart offset of two exclusive 128 KiB pages")
    ap.add_argument("--output", type=Path, help="temporary host test executable")
    ap.add_argument("--serial", action="store_true", help="issue staged reads only at demand")
    args = ap.parse_args()
    if args.scratch and (args.scratch % 0x20000 or not 0x400000 <= args.scratch <= 0x37c0000):
        ap.error("scratch must cover two aligned SDRAM pages outside the ROM and reserved upper cart")
    env = environment(args.scratch, args.serial)
    if args.action == "host":
        if not args.output:
            ap.error("host requires --output")
        host(env, args.output, args.serial)
    else:
        env[args.action]()


if __name__ == "__main__":
    main()
