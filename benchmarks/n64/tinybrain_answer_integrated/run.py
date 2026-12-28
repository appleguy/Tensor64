"""Compose published .356/.357/.359 sources in memory for an offline integrated fixture."""
import argparse
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
RDRAM = "46bb28ac0842984690e7839fe9acc67cdf718ce1"
RESIDENT = "a96523d96cd479dc3a54383b55ad52532fe52d30"
PAIR = "b109640877b2a827c7ad4a69c5c313a54a051048"
RDRAM_DIR = "tinybrain_answer_rdram"
RESIDENT_DIR = "tinybrain_answer_resident"
PAIR_DIR = "tinybrain_q4_pair/spacing/bands/native"
PIN = "/Volumes/NVM/T64-build/tinybrain-answer-integrated-20261228"


def blob(rev, name):
    return subprocess.check_output(["git", "show", f"{rev}:benchmarks/n64/{name}"],
                                   cwd=HERE, text=True)


def import_pin(rev, name):
    path = N64 / name
    source = blob(rev, name)
    if path.read_text() != source:
        raise ValueError(f"Donor drift: {name}")
    spec = importlib.util.spec_from_file_location(path.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one donor anchor: {old!r}")
    return source.replace(old, new, 1)


def own(name):
    return (HERE / name).read_text()


def manifest(plan):
    pins = plan.build()
    rows = "\n".join(f"    {{{p.file_sector}u, {p.sectors}u, 0x{plan.CART+p.offset:08x}u}},"
                     for p in pins)
    definitions = blob(RESIDENT, f"{RESIDENT_DIR}/resident.inc")
    definitions = once(definitions, "pending.valid", "pending.state != EMPTY")
    definitions = once(definitions, "entry == RESIDENT_COUNT ? CART + page * STAGE_SPAN : resident_map[entry].cart",
                       "entry < RESIDENT_COUNT ? resident_map[entry].cart : CART + page * STAGE_SPAN")
    return once(definitions, '#include "resident_map.inc"', f"""
enum {{ RESIDENT_GRANT_START = {plan.GRANT[0]}, RESIDENT_GRANT_END = {plan.GRANT[1]},
       RESIDENT_FILE_BYTES = {plan.BYTES} }};
static const struct resident_span resident_map[] = {{
{rows}
}};
""")


def core(source, paired=True):
    source = once(source, "extern int tb_band_progress(bool terminal);",
                  "extern int tb_band_progress(bool terminal, bool paired_q4);\n"
                  """static unsigned projection_landing;

int tb_landing_id(const void *dst, unsigned bytes)
{
    if (dst == buffer && bytes <= sizeof buffer) return 0;
    if (dst == buffer + SECTOR && bytes <= sizeof buffer - SECTOR) return 0;
    if (dst == band_extra.data && bytes <= sizeof band_extra.data) return 1;
    if (dst == band_extra.data + SECTOR && bytes <= sizeof band_extra.data - SECTOR) return 1;
    return -1;
}""")
    source = once(source, "    unsigned landing = 0;\n", "")
    source = once(source, "landing ? band_extra.data : buffer", "projection_landing ? band_extra.data : buffer")
    source = once(source, "(n >= current.rows - base || data != buffer ? buffer : band_extra.data)",
                  "(data != buffer ? buffer : band_extra.data)")
    source = once(source, "        landing ^= 1u;", "        projection_landing ^= 1u;")
    source = once(source, "n < rows - base && type != VALUE_STRIPE32", "(n < rows - base || after.rows > 0)")
    source = once(source, "tb_band_progress(false)", "tb_band_progress(false, false)")
    source = once(source, "tb_band_progress(true)", "tb_band_progress(true, false)")
    source = once(source, """        if (type == VALUE_STRIPE32)
            project_value_stripes(data + skip, jobs, count, base, n);
        else""", """        if (type == VALUE_STRIPE32) {
            for (int stripe = 0; stripe < n; stripe += TB_V8_V_ROWS) {
                project_value_stripes(data + skip + stripe * stride, jobs, count,
                                      base + stripe, TB_V8_V_ROWS);
                if (progressing && stripe + TB_V8_V_ROWS < n && tb_band_progress(false, false))
                    return fail("V stripe PI progress failed");
            }
        } else""")
    if not paired:
        return source

    for name in ("transform.py", "whole.h"):
        if (N64 / PAIR_DIR / name).read_text() != blob(PAIR, f"{PAIR_DIR}/{name}"):
            raise ValueError(f"Paired Q4 donor drift: {name}")
    for name in ("q4_pair.h", "spacing/order.h"):
        if (N64 / "tinybrain_q4_pair" / name).read_text() != blob(PAIR, f"tinybrain_q4_pair/{name}"):
            raise ValueError(f"Paired Q4 donor drift: {name}")
    pair = import_pin(PAIR, f"{PAIR_DIR}/transform.py")
    source = pair.transform(source)
    source = once(source, "const int q4_whole = q4_prompt &&",
                  "const int q4_whole = TB_PAIR_ACTIVE && q4_prompt &&")
    source = once(source, "    int base, rows, stride;\n};",
                  "    int base, rows, stride;\n    bool progress;\n    int error;\n};")
    source = once(source, "    const struct tb_q4_native_band *band = state;",
                  "    struct tb_q4_native_band *band = state;\n    if (band->error) return;")
    for step, dot, pair_flag in (
        (16, "out_x[r] = tb_v8_dot_q4(row, x->in, D);", "false"),
        (8, "tb_q4_native_pair(row, x->in, y->in, out_x+r, out_y+r);", "true"),
    ):
        source = once(source, "        for (int r = 0; r < band->rows; ++r, row += band->stride)\n            " + dot,
                      f"""        for (int r = 0; r < band->rows; ++r, row += band->stride) {{
            {dot}
            if (band->progress && r + 1 < band->rows && (r + 1) % {step} == 0 &&
                tb_band_progress(false, {pair_flag})) {{
                band->error = -1;
                return;
            }}
        }}""")
    source = once(source, "static __attribute__((noinline)) void tb_q4_native_whole(",
                  "static __attribute__((noinline)) int tb_q4_native_whole(")
    source = once(source, "int count, int base, int rows, int stride)\n{",
                  "int count, int base, int rows, int stride, bool progress)\n{")
    source = once(source, "{data, jobs, base, rows, stride};", "{data, jobs, base, rows, stride, progress, 0};")
    source = once(source, "    tb_q4_pair_spaced(count, tb_q4_native_range, &band);\n}",
                  "    tb_q4_pair_spaced(count, tb_q4_native_range, &band);\n    return band.error;\n}")
    return once(source, """        if (q4_whole)
            tb_q4_native_whole(data + skip, jobs, count, base, n, stride);
        else""", """        if (q4_whole) {
            if (tb_q4_native_whole(data + skip, jobs, count, base, n, stride, progressing))
                return fail("Paired Q4 PI progress failed");
        } else""")


def transport(raw, plan):
    start = raw.index("static uint64_t band_len_lo, band_idle_at;")
    end = raw.index("static void transport_cleanup_begin(", start)
    target = blob(RDRAM, f"{RDRAM_DIR}/target.inc")
    target = once(target, "unsigned bytes, unsigned page)", "unsigned bytes, uint32_t cart)")
    target = once(target, "CART + page * STAGE_SPAN", "cart")
    impl = once(own("transport.inc"), "/* MANIFEST */", manifest(plan))
    front = raw[:start].replace("uint32_t count, unsigned page)", "uint32_t count, uint32_t cart)")
    front = front.replace("CART + page * STAGE_SPAN", "cart")
    raw = front + "static uint64_t band_len_lo, band_idle_at;\n" + target + impl + "\n" + raw[end:]
    raw = once(raw, """    if (band_pi_live)
        fast_error = FAST_PI;
    const bool leased = pending.valid || plan.valid;""", """    if (pending.state == PI_OWNED) {
        band_dma_finish();
        fast_error = FAST_PI;
    }
    const bool leased = pending.state != EMPTY || plan.valid;""")
    begin = raw.index('    emit("TBAR,RDRAM,')
    end = raw.index('    emit("TBAR,FAST,', begin)
    raw = raw[:begin] + """    emit("TBAR,SOURCE,scratch=%" PRIu64 ",fill=%" PRIu64 ",hit=%" PRIu64
         ",paired=%" PRIu64 ",written=%" PRIu64 ",saved=%" PRIu64 "\\n",
         launches[SCRATCH], launches[RESIDENT_FILL], launches[RESIDENT_HIT], paired_launches,
         resident_fills, resident_sectors);
    emit("TBAR,PROGRESS,sd=%" PRIu64 ",pi=%" PRIu64 ",work=%" PRIu64 ",tail=%" PRIu64
         ",copies=%" PRIu64 ",copy=%" PRIu64 "\\n", sd_checks, pi_checks, progress_ticks,
         terminal_ticks, copy_count, copy_ticks);
""" + raw[end:]
    return raw


def joined_source(paired, link=False):
    sys.path.insert(0, str(HERE.parents[2]))
    plan_code = blob(RESIDENT, f"{RESIDENT_DIR}/plan.py")
    plan = types.ModuleType("integrated_manifest")
    sys.modules[plan.__name__] = plan
    exec(plan_code, vars(plan))
    rdram = import_pin(RDRAM, f"{RDRAM_DIR}/run.py")
    if link:
        rdram.PIN, rdram.ROM = PIN, "tinybrain_answer_integrated.z64"
        code = inspect.getsource(rdram.donor).replace("tinybrain_answer_rdram",
                                                       "tinybrain_answer_integrated")
        scope = vars(rdram).copy()
        exec(code, scope)
        env = scope["donor"](True)
    else:
        env = rdram.donor(True)
    units = env["UNITS"]
    result = env["variant_source"]
    return core(result(units["tinybrain.o"]), paired), transport(result(units["answer.o"]), plan), plan, rdram, env


def host(output, paired):
    code, raw, plan, rdram, env = joined_source(paired)
    impl = rdram.part(raw, "static int stage_begin", "/* This entry is called only")
    target = rdram.part(impl, "static uint64_t band_len_lo,", "enum source_kind")
    mock = own("mock.inc")
    start = mock.index("static bool band_dma_finish(void)")
    impl = once(impl, target, mock[:start] + "static bool band_dma_finish(void);\n") + mock[start:]
    fixture = blob(RESIDENT, f"{RESIDENT_DIR}/test.c")
    fixture = prepare_test(fixture)
    _, head, layers = plan.model_layout()
    _, layer = layers[0]
    dims = f'enum {{ H_AT={head}, ' + ", ".join(
        f"{k.upper()}_AT={layer[k]}" for k in ("q", "k", "v", "o", "attn_norm")) + " };"
    dual = rdram.dual
    maps = (dual.fast.blob(dual.AHEAD, "tinybrain_answer_ahead/ahead.h")
            + dual.fast.include("policy.h") + dual.fast.blob(dual.fast.CORE, "tinybrain/sectors.h"))
    for marker, body in (("LAYOUT", dims), ("MAP", maps), ("TRANSPORT", impl),
                         ("HOOK", dual.hook().replace("return tb_dual_offer(", "return trace_offer("))):
        fixture = once(fixture, f"/* {marker} */", body)
    body = ("#define TB_V8\nstatic void capture(int,float);\nstatic int pair_enabled;\n#define TB_PAIR_ACTIVE pair_enabled\n"
            f"#define TB_INTEGRATED_PAIR {int(paired)}\n#define TB_CAPTURE_LOGIT capture\n" +
            code + fixture + env["source"](env["UNITS"]["vocab.o"]))
    subprocess.run(["clang", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-Wno-unused-function", "-Wno-unknown-attributes", "-ffp-contract=off",
                    "-fno-fast-math", "-ffunction-sections", "-fdata-sections",
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                    "-Wl,-dead_strip", "-x", "c", "-", "-lm", "-o", str(output)],
                   input=body, text=True, check=True)
    subprocess.run([str(output.resolve())], check=True)


def prepare_test(fixture):
    fixture = fixture[:fixture.index("static void failures(void)")] + own("test.inc")
    fixture = once(fixture, "static uint8_t payload(uint32_t pos)", """enum {
    E_GATE = 29657824, E_UP = 35043040, E_DOWN = 21916384
};
static bool expert_down6;
static uint8_t payload(uint32_t pos)""")
    fixture = once(fixture, "    const struct { unsigned start, end, block, scale; } t[] = {", """
    if (value_stripe32 && pos >= V_AT && pos < V_AT + KV * 816) {
        const unsigned offset = pos - V_AT;
        const unsigned stripe = offset / (32 * 816);
        const unsigned block = offset % (32 * 816) / 34;
        const unsigned row = stripe * 32 + block % 32;
        const unsigned group = block / 32;
        pos = V_AT + row * 816 + group * 34 + offset % 34;
    }
    const struct { unsigned start, end, block, scale; } t[] = {""")
    fixture = once(fixture, "{H_AT,H_AT+TB_VOCAB*630,210,208}", """{H_AT,H_AT+TB_VOCAB*630,210,208},
        {E_GATE,E_GATE+HIDDEN*432,144,0}, {E_UP,E_UP+HIDDEN*432,144,0},
        {E_DOWN,E_DOWN+D*(expert_down6 ? 420 : 288),
         expert_down6 ? 210 : 144, expert_down6 ? 208 : 0}""")
    fixture = once(fixture, "static unsigned live_scratch;\n", "")
    fixture = once(fixture, "        assert(bit!=live_scratch);\n", "")
    start = fixture.index("    live_scratch=pending.valid")
    end = fixture.index("    return measured_read", start)
    fixture = fixture[:start] + fixture[end:]
    fixture = once(fixture, "!pending.valid", "pending.state == EMPTY")
    fixture = once(fixture, "    const unsigned n=mode==0 ? 3 : 1;",
                   """    const unsigned n=mode==0 ? 3 : 1;
    model_overlap = !control;
    pair_enabled = !control;
    projection_landing = 0;
    hold_sd_once = true;""")
    fixture = once(fixture, "    uint64_t h0=resident_hits,", """    const uint64_t a0 = launches[SCRATCH], a1 = launches[RESIDENT_FILL],
        a2 = launches[RESIDENT_HIT], p0 = paired_launches;
    uint64_t h0=resident_hits,""")
    fixture = once(fixture, "           resident_fills-f0,resident_hits-h0,concurrent-cc0);",
                   """           resident_fills-f0,resident_hits-h0,concurrent-cc0);
    printf("launches label=%s scratch=%"PRIu64" fill=%"PRIu64" hit=%"PRIu64" paired_q4=%"PRIu64"\\n",
           label, launches[SCRATCH]-a0,launches[RESIDENT_FILL]-a1,
           launches[RESIDENT_HIT]-a2,paired_launches-p0);""")
    return once(fixture, "/* TRANSPORT */", "#define TB_RDRAM_OVERLAP model_overlap\n/* TRANSPORT */")



def link():
    code, raw, _, _, env = joined_source(True, link=True)
    parent = env["variant_source"]
    raw = once(raw, "static void transport_cleanup_begin(void)", """bool tb_integrated_bind(
    uint32_t base, uint32_t bytes, uint32_t grant_start, uint32_t grant_end)
{
    return cart_size >= grant_end && resident_bind(base, bytes, grant_start, grant_end);
}

static void transport_cleanup_begin(void)""")

    def variant(unit):
        if unit.name == "tinybrain.c":
            return "#define TB_PAIR_ACTIVE 1\n" + code
        if unit.name == "answer.c":
            return raw.replace("TBAR,", "TBI,").replace("tbar28", "tbi28")
        source = parent(unit)
        if unit.name == "sd_reader.c":
            # Explicitly withhold a cartridge arena from the offline link.
            return once(source, "    ready = true;\n    return 0;", """    ready = true;
    extern bool tb_integrated_bind(uint32_t, uint32_t, uint32_t, uint32_t);
    tb_integrated_bind(disk.base, disk.bytes, 0, 0);
    return 0;""")
        return source

    env["variant_source"] = variant
    env["build"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--link", action="store_true")
    parser.add_argument("--scalar", action="store_true")
    args = parser.parse_args()
    if args.link:
        link()
    elif args.output:
        host(args.output, not args.scalar)
    else:
        parser.error("choose an output or --link")
