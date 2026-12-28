"""Compose the two value reducers into the pinned concurrent layer."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NAME = "v6_qkv_wide"
MAC_PIN = "v6-qkv-wide-20261228"
ARM_ORDER = "cwwcwccwcw"
DONOR = "ef1fd6799102b4a78a92b5ac3e26479ea2226ce0"
SCHEDULE = "2dbae080c0d3fa7dfc212179faab5e9e4461779a"
DONOR_DIR = HERE.parent / "v6_qkv_concurrent"


def blob(pin, path):
    return subprocess.check_output(
        ["git", "-C", REPO, "show", f"{pin}:{path.relative_to(REPO)}"]
    )


def module(name, path, source):
    result = ModuleType(name)
    result.__file__ = str(path)
    sys.modules[name] = result
    exec(compile(source, str(path), "exec"), vars(result))
    return result


def donor_source(name):
    return blob(DONOR, DONOR_DIR / name).decode()


for filename in ("strip.S", "concurrent.inc"):
    if (DONOR_DIR / filename).read_bytes() != blob(DONOR, DONOR_DIR / filename):
        raise ValueError(f"Changed concurrent fixture input: {filename}")

donor = module("concurrent_emit", DONOR_DIR / "emit.py", donor_source("emit.py"))
once = donor.once


def for_wide(source):
    return (source.replace(donor.MAC_PIN, MAC_PIN).replace(donor.NAME, NAME)
            .replace("V6QC,", "V6QW,").replace("v6qc28", "v6qw28"))


def dot_asm():
    path = HERE.parent / "v6_value_throughput" / "schedule.py"
    scheduler = module("wide_schedule", path, blob(SCHEDULE, path))
    ops = scheduler.schedule(list(scheduler.wide_ops(1, 2)), 4, 2, "first")
    assert len(ops) == 800
    lines = [f"mtc1 $zero,$f{i}" for i in range(16)]
    lines += ["v6qw_dot_begin:"]
    for op in ops:
        asm = op.asm()
        for old, new in (("$a0", "%[weights]"), ("$a1", "%[input]"), ("$a3", "%[lut]")):
            asm = asm.replace(old, new)
        lines.append(asm)
    lines += ["v6qw_dot_end:"]
    lines += [f"add.s $f{i},$f{i},$f{i+1}" for i in range(0, 16, 2)]
    lines += [f"add.s %[s{r}],$f{4*r},$f{4*r+2}" for r in range(4)]
    return "\n".join(f'        "{line}\\n\\t"' for line in lines)


def compose(kind):
    src = for_wide(donor.compose(kind)) if kind != "carrier" else donor.compose(kind)
    if kind not in ("guest", "host"):
        return src
    wide = (HERE / "wide.inc").read_text()
    if kind == "guest":
        wide = once(wide, "        /* DOT_ASM */", dot_asm())
    src = once(src, "static void __attribute__((noinline))\nproject_stripe_scheduled",
               wide + "\nstatic void __attribute__((noinline))\nproject_stripe_scheduled")
    if kind == "host":
        return once(

            src, "            return 7;\n    }", """            return 7;
        for (unsigned s=0; s<2; ++s) {
            const uint8_t *stripe=weights+s*V_BYTES/2;
            float *out=vmap.out+s*STRIPE;
            project_wide(stripe,out,0,2);
            project_wide(stripe,out,2,6);
            project_wide(stripe,out,8,8);
            project_wide(stripe,out,16,2);
            project_wide(stripe,out,18,6);
        }
        if (verify_v(b,vmap.out))
            return 8;
    }""")
    src = once(src, f'static const char policies[]="{donor.ARM_ORDER}";',
               f'static const char policies[]="{ARM_ORDER}";')
    src = once(src, "bool grouped,diagnostic,full,concurrent;", "bool grouped,diagnostic,full;")
    src = once(src, "concurrent_train(run_state *r)", "concurrent_train(run_state *r, value_project project)")
    src = once(src, "project_scheduled(weights,out,group,head);", "project(weights,out,group,head);")
    src = once(src, "project_scheduled(weights,out,group+head,8-head);", "project(weights,out,group+head,8-head);")
    src = once(src, "run_case(run_state *r,timeline *time)",
               "run_case(run_state *r,timeline *time,value_project project)")
    src = once(src, "    if (r->concurrent)\n        concurrent_train(r);\n    else\n        grouped_train(r);",
               "    concurrent_train(r,project);")
    src = once(src, "if (r->diagnostic && r->concurrent)", "if (r->diagnostic)")
    src = once(src, "        state.concurrent=policies[id]=='c';",
               "        value_project project=policies[id]=='w' ? project_wide : project_scheduled;")
    return once(src, "run_case(&state,&time);", "run_case(&state,&time,project);")


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("kind")
    args = cli.parse_args()
    print(compose(args.kind), end="")
