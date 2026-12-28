"""Build the lease fixture from checked, read-only consumer donors."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
STREAM = "3b199b971ffd6a2e25cef732400bac8a380ecebc"
BANK = "c6718b86a5721a2634084c1a16d39c738e448d79"
HEAD = "edd2b330b9972004a6a04ce442c1122eaadb56e2"


def blob(pin, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{name}"],
        cwd=HERE, text=True,
    )


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Expected one pinned match for {old!r}")
    return src.replace(old, new)


def original(pin, name, files, arg):
    for file in files:
        path = f"{name}/{file}"
        if (BENCH / path).read_text() != blob(pin, path):
            raise ValueError(f"{path} differs from pin")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", arg], cwd=BENCH / name, text=True,
    )


def bank(arg):
    return original(BANK, "v6_bank_pi", ("emit.py",), arg)


def core():
    upstream = original(STREAM, "v6_consumer_stream", ("emit.py", "layout.h", "guest.inc"), "guest")
    core, stream = upstream.split("/* End-exclusive sizes and address families", 1)
    core = once(core, '{"dn6",64,2,1,true}', '{"head6",104,3,1,true}')
    core = once(core, "static uint32_t pattern(unsigned row",
                "static unsigned fixture_salt;\nstatic uint32_t pattern(unsigned row")
    core = once(core, "(j + 7)*0x9e3779b9u ^ salt;", "(j + 7)*0x9e3779b9u ^ salt ^ fixture_salt;")
    core = once(core, 'shapes=3,raw=768,logits=192', 'shapes=3,raw=952,logits=232')
    core = once(core, "static void reduce(shape p, unsigned ix)", """
#ifdef N64
static const tile6 *leased_head;
#endif
static void reduce(shape p, unsigned ix)""")
    core = once(core, """    if (p.q6)
        reduce6(dst,&returned[ix],packed.q6[ix].halves+Q6_DMA/2,a);
    else""", """    if (p.q6) {
        const tile6 *packet = packed.q6;
#ifdef N64
        if (leased_head)
            packet = leased_head;
#endif
        reduce6(dst,&returned[ix],packet[ix].halves+Q6_DMA/2,a);
    } else""")
    return core, "/* End-exclusive sizes and address families" + stream


def host():
    src, _ = core()
    return "\n".join(("#define main donor_main", src.split("\n#else\n", 1)[0],
                      "#endif\n#undef main", local("plan.h"), local("host.inc")))


def guest():
    src, stream = core()
    layout = blob(HEAD, "v6_head_stream/dual_rsp.inc").split("typedef struct", 1)[0]
    layout = once(layout, "sizeof(act6) == 288", "sizeof(acts6[0]) == 288")
    stream = once(stream, "static unsigned weight_bank", """
static const placement dual6 = {
    "d6", {A0,A1}, {W0,W1}, {O0,O1}, ACT6_BYTES, WEIGHT6, OUT6, 2, 0x20,
};
static unsigned weight_bank""")
    stream = once(stream, "static unsigned act_bank(unsigned tile)", "static unsigned act_bank(shape p, unsigned tile)")
    stream = stream.replace("ROW_TILES", "tile_rows(p)").replace(", tile_rows(p) = 8", "")
    stream = stream.replace("act_bank(i)", "act_bank(p,i)").replace("act_bank(next)", "act_bank(p,next)")
    stream = stream.replace("act_bank(n-1)", "act_bank(p,n-1)")
    stream = once(stream, "m == &single6 ? 32 : 16", "m->tile == Q6_DMA ? 32 : 16")
    stream = once(stream, "return p.q6 ? packed.q6[tile].bytes : packed.q4[tile].bytes;",
                  "return p.q6 ? (leased_head ? leased_head[tile].bytes : packed.q6[tile].bytes) : packed.q4[tile].bytes;")
    stream = once(stream, "packed.q4[next].bytes", "weight_ptr(p,next)")
    start = stream.index("static __attribute__((noreturn)) void finish(")
    stop = stream.index("static __attribute__((noinline)) void wait_slow", start)
    stream = stream[:start] + "static void fail(const char *) __attribute__((noreturn));\n" + stream[stop:]
    stream = stream[:stream.index("static uint32_t digest(")]
    prefix = "\n".join(bank("sdk/" + h) for h in ("crash_recovery.h", "common/t64_status.h", "sc64aux.h"))
    return "\n".join((prefix, src, layout, stream, local("plan.h"), local("guest.inc"), "#endif"))


def local(name):
    return (HERE / name).read_text()


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        result = guest()
    elif name == "host":
        result = host()
    else:
        result = bank(name)
        if name == "rules":
            result = result.replace("v6_bank_pi", "v6_runtime_lease").replace("T64 V6 Bank PI", "T64 V6 Lease")
            result = once(result, "--wrap=debug_assert_func_f", "--wrap=debug_assert_func_f --wrap=surface_alloc")
    print(result)
