"""Reuse immutable .24.10 build inputs and instrument the outer Count path."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent / "v6_consumer_pi"
BASE = "c75fc05de2c858acd420861f878965d1772845d2"


def pinned(name):
    return subprocess.check_output(["git", "cat-file", "blob",
                                    f"{BASE}:benchmarks/n64/v6_consumer_pi/{name}"],
                                   cwd=HERE, text=True)


def once(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"unexpected pinned fragment {before}")
    return src.replace(before, after)


def base_emit(name):
    for f in ("emit.py","guest.c","host.c","plan.h"):
        if (BASE_DIR / f).read_text() != pinned(f):
            raise ValueError(f"{f} differs from pinned input")
    return subprocess.check_output([sys.executable, "-B", "emit.py", name],
                                   cwd=BASE_DIR, text=True)


def guest():
    src = base_emit("guest").replace("v6_consumer_pi", "v6_consumer_count").replace("v6pi27", "v6cnt27")
    src = once(src, "typedef struct {\n    unsigned issue, work, tail, total, len, len_end;",
               (HERE/"count.h").read_text() + """
typedef struct {
    raw_count raw;
    unsigned len, len_end;""")
    src = once(src, "static paired_case measured(shape p, unsigned bytes)",
               "static __attribute__((noinline,noclone)) paired_case measured(shape p, unsigned bytes)")
    src = once(src, "    unsigned start = count();\n    if (bytes) {",
               """    unsigned len_reg = bytes ? bytes-1 : 0;
    __asm__ volatile ("" : "+r"(len_reg) :: "memory");
    const unsigned start = SNAPSHOT(start);
    if (bytes) {""")
    src = once(src, "        *PI_WR_LEN = bytes-1;", "        *PI_WR_LEN = len_reg;")
    for boundary in ("work_start","tail_start","end"):
        src = once(src, f"    unsigned {boundary} = count();", f"    const unsigned {boundary} = SNAPSHOT({boundary});")
    src = once(src, """    c.issue = work_start-start;
    c.work = tail_start-work_start;
    c.tail = end-tail_start;
    c.total = end-start;""", """    __asm__ volatile ("" ::: "memory");
    c.raw = (raw_count){start,work_start,tail_start,end};""")
    src = once(src, """    debugf("V6P,CASE,id=%u,shape=%s,arm=%c,tiles=%u,bytes=%u,in=%u,out=%u,issue=%u,work=%u,act=%u,drain=%u,tail=%u,total=%u\\n",
           id,p.name,active?'a':'i',n,bytes,n*sp_in+p.slabs*act,n*sp_out,
           c.issue,c.work,c.sp.act,c.sp.drain,c.tail,c.total);""",
               """    const raw_count r = c.raw;
    debugf("V6P,CASE,id=%u,shape=%s,arm=%c,tiles=%u,bytes=%u,in=%u,out=%u,issue=%u,work=%u,act=%u,drain=%u,tail=%u,total=%u,warm=%u\\n",
           id,p.name,active?'a':'i',n,bytes,n*sp_in+p.slabs*act,n*sp_out,
           r.work_start-r.start,r.tail_start-r.work_start,c.sp.act,c.sp.drain,
           r.end-r.tail_start,r.end-r.start,(unsigned)(id%8 == 0));
    debugf("V6P,STAMP,id=%u,start=%u,work_start=%u,tail_start=%u,end=%u\\n",
           id,r.start,r.work_start,r.tail_start,r.end);""")
    src = once(src, "arms=iaai,cases=16", "arms=iaaiaiia,cases=32")
    src = once(src, "        paired_case receipts[4];",
               "        const char order[] = \"iaaiaiia\";\n        paired_case receipts[sizeof order-1];")
    src = once(src, "collected < 4", "collected < sizeof order-1")
    src = once(src, "i == 1 || i == 2 ? lengths[k] : 0", "order[i] == 'a' ? lengths[k] : 0")
    src = once(src, "bool active = i == 1 || i == 2;", "bool active = order[i] == 'a';")
    src = once(src, "emit_case(p,4*k+i,", "emit_case(p,8*k+i,")
    return once(src, "    finish(0);\n}", "    count_microcheck();\n    finish(0);\n}")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        result = guest()
    elif name == "driver":
        result = pinned("build.sh").replace("v6-consumer-pi-20261227","v6-consumer-count-20261227")
        result = result.replace("v6_consumer_pi","v6_consumer_count")
        result = result.replace("python3 -B carrier.py |", "python3 -B emit.py carrier | python3 -B - |")
        result = result.replace("<carrier.py", "< <(python3 -B emit.py carrier)")
    elif name == "carrier":
        result = pinned("carrier.py")
    else:
        result = base_emit(name).replace("v6_consumer_pi","v6_consumer_count").replace(
            "T64 V6 Consumer PI","T64 V6 Count") if name == "rules" else base_emit(name)
    sys.stdout.write(result)
