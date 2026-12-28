"""Compose the V6QT fixture with the pinned V6X32 instruction schedule."""
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "v6_qkv_train"
TRAIN_PIN = "323ab8a520ee6c782d3a09f26301779266ecabd8"
STRIPE = HERE.parent / "v6_value_exact32"
STRIPE_PIN = "e2ae247ff"
NAME = "v6_qkv_train_scheduled"
ARMS = "llllllllttttttttlltt"
IMPLS = "bssbsbbsbssbsbbsbsbs"
DIAG = 16
CASES = len(ARMS)


def pinned(folder, revision, name):
    data = subprocess.check_output(
        ["git", "show", f"{revision}:benchmarks/n64/{folder.name}/{name}"], cwd=HERE)
    if (folder / name).read_bytes() != data:
        raise ValueError(f"donor drift: {folder.name}/{name}")
    return data.decode()


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return src.replace(old, new, 1)


def with_dot(src):
    pin = pinned(STRIPE, STRIPE_PIN, "scheduled.inc")
    pinned(STRIPE, STRIPE_PIN, "emit.py")
    schedule = runpy.run_path(str(STRIPE / "emit.py"))["block_schedule"]().rstrip()
    kernel = once(pin, "        SCHEDULE", schedule).replace("v6x32_dot_", "v6qts_dot_")
    signature = src.index("\nproject_groups(")
    original = src[src.rindex("static ", 0, signature):src.index("\n}\n", signature)+3]
    body = original
    if '#line 1 "guest.inc"' in src:
        body = once(body, "__attribute__((noinline))", "__attribute__((noinline,noclone))")
    body = once(body, "\nproject_groups(", "\nproject_scheduled(")
    body = once(body, "unsigned first_group)", "unsigned first_group, unsigned groups)")
    body = once(body, "g<first_group+8", "g<first_group+groups")
    body = once(body, "add_block_pair(w,w+BLOCK,x,", "add_scheduled_pair(w,x,")
    # Sharing the scheduled dot keeps it, the stock reader and the reducers
    # in one I-cache index span. Select only at a stripe or window boundary.
    addition = kernel + body + """
static void __attribute__((noinline))
project_stripe_scheduled(const uint8_t *w, float *out)
{
    project_scheduled(w,out,0,GROUPS);
}

static void __attribute__((noinline))
project_groups_scheduled(const uint8_t *w, float *out, unsigned first_group)
{
    project_scheduled(w,out,first_group,8);
}
"""
    key = '#line 1 "host.inc"' if '#line 1 "host.inc"' in src else '#line 1 "guest.inc"'
    return once(src, key, addition + key)


def compose(kind):
    for name in ("emit.py", "plan.h", "fixtures.inc", "guest.inc", "host.inc"):
        pinned(TRAIN, TRAIN_PIN, name)
    original = runpy.run_path(str(TRAIN / "emit.py"))["emit"](kind)
    if kind == "rules":
        original = once(original, "-fno-fast-math -ffp-contract=off -x c -c -",
                        "-mfix4300 -fno-fast-math -ffp-contract=off -x c -c -")
        return original.replace(TRAIN.name, NAME).replace("T64 V6 QKV Train", "T64 V6 QKV Scheduled")
    if kind not in ("guest", "host"):
        return original

    src = with_dot(original)
    if kind == "host":
        needle = "        if (verify_v(b,vmap.out))\n            return 5;"
        extra = """
        for (unsigned s=0; s<2; ++s)
            project_stripe_scheduled(weights+s*V_BYTES/2,vmap.out+s*STRIPE);
        if (verify_v(b,vmap.out))
            return 6;
        for (unsigned s=0; s<2; ++s)
            for (unsigned g=0; g<24; g+=8)
                project_groups_scheduled(weights+s*V_BYTES/2,vmap.out+s*STRIPE,g);
        if (verify_v(b,vmap.out))
            return 7;"""
        return once(src, needle, needle + extra).replace("V6QT,", "V6QTS,").replace(
            "v_out=512", "v_out=1024")

    src = once(src, "CASES=10", f"CASES={CASES}")
    src = once(src, 'static const char arms[] = "lttltlltlt";',
               f'static const char arms[] = "{ARMS}";\n'
               f'static const char impls[] = "{IMPLS}";\n'
               '_Static_assert(sizeof impls == sizeof arms, "one implementation per case");')
    src = once(src, "static uint32_t act_before;", """static uint32_t act_before;
static void (*stripe_reader)(const uint8_t *, float *);
static void (*group_reader)(const uint8_t *, float *, unsigned);""")
    src = once(src, "        project_stripe(w,vmap.out);", "        stripe_reader(w,vmap.out);")
    src = once(src, "        project_stripe(w+V_BYTES/2,vmap.out+STRIPE);",
               "        stripe_reader(w+V_BYTES/2,vmap.out+STRIPE);")
    src = once(src, "            project_groups(w+stripe*V_BYTES/2,",
               "            group_reader(w+stripe*V_BYTES/2,")
    src = once(src, "arm=%c,diag=%u", "arm=%c,impl=%c,diag=%u")
    src = once(src, "id,arms[id],r->diagnostic,", "id,arms[id],impls[id],r->diagnostic,")
    src = once(src, "arms=%s,diag_first=8", f"arms=%s,impls=%s,diag_first={DIAG}")
    src = once(src, r'611328\n",arms);', r'611328\n",arms,impls);')
    src = once(src, "        start_case(&state,arms[id],id>=8);",
               f"""        const bool scheduled = impls[id]=='s';
        stripe_reader=scheduled ? project_stripe_scheduled : project_stripe;
        group_reader=scheduled ? project_groups_scheduled : project_groups;
        start_case(&state,arms[id],id>={DIAG});""")
    return (src.replace("V6QT,", "V6QTS,").replace("v6qt28", "v6qts28")
            .replace("cases=10", f"cases={CASES}").replace(TRAIN.name, NAME))


if __name__ == "__main__":
    print(compose(sys.argv[1]), end="")
