"""Emit the distinct V6H successor from the immutable matched-stream pin."""
import sys

from emit import HERE, blob, emit, once

BASE = "a2b6bfb6bb4b431711b152943385f50a164e6cb2"


def check_inputs():
    for name in ("build.sh","emit.py","guest.c","carrier.c","plan.h"):
        old = blob(BASE,"v6_head_stream/"+name)
        if (HERE/name).read_text() != old:
            raise ValueError(f"{name} differs from the original V6H pin")


def guest():
    source = emit("guest")
    source = once(source,'t64_status_init("v6_head_stream","v6head27")',
                  't64_status_init("v6_head_bounded","v6hbd27")')
    start = source.index("static void fail(const char *why)\n{")
    source = source[:start] + (HERE/"window.inc").read_text() + "\n" + source[start:]
    source = once(source,"    float best = -__builtin_inff();\n    unsigned start = count();",
                  "    float best = -__builtin_inff();\n    open_window();\n    unsigned start = count();")
    source = once(source,"    s->end = count();\n    s->start = start;",
                  "    s->end = count();\n    close_window(case_windows+completed);\n    s->start = start;")
    source = once(source,"    unsigned bad = 0;\n    for (unsigned k",
                  "    unsigned bad = 0, index = 0;\n    for (unsigned k")
    source = once(source,"            complete_band(arm,b,&t,false);",
                  "            open_window();\n            complete_band(arm,b,&t,false);\n"
                  "            close_window(transport_windows+index++);")
    first = source.index("    saved_irq =",source.rindex("int main(void)"))
    end = source.index("    unsigned errors = 0;",first)
    source = source[:first] + source[end:]
    source = once(source,"    bool restored = restore();\n    errors += !restored;",
                  """    bool restored = true;
    for (unsigned i = 0; i < completed; ++i)
        restored &= case_windows[i].ok;
    for (unsigned i = 0; i < TRANSPORT_WINDOWS; ++i)
        restored &= transport_windows[i].ok;
    errors += !restored;""")
    source = once(source,"V6H,HEAD,schema=1","V6H,HEAD,schema=2")
    source = once(source,"(unsigned)profile_boot,(unsigned)profile.data);",
                  "(unsigned)profile_boot,(unsigned)case_windows[0].pi.data);")
    first = source.index('    debugf("V6H,PROFILE,mode=')
    end = source.index('    debugf("V6H,TRANSPORT,',first)
    return source[:first] + """    for (unsigned i = 0; i < completed; ++i) {
        emit_window("case",i,case_windows+i);
        emit_sample(i,receipts+i);
    }
    for (unsigned i = 0; i < TRANSPORT_WINDOWS; ++i)
        emit_window("transport",i,transport_windows+i);
""" + source[end:]


def build():
    script = blob(BASE,"v6_head_stream/build.sh")
    return (script.replace('cd "$(dirname "$0")"\n',"")
            .replace("v6-head-stream-20261227","v6-head-bounded-20261227")
            .replace("v6_head_stream.z64","v6_head_bounded.z64")
            .replace("emit.py","bounded.py"))


if __name__ == "__main__":
    check_inputs()
    name = sys.argv[1]
    if name == "build":
        sys.stdout.write(build())
    elif name == "guest":
        sys.stdout.write(guest())
    else:
        sys.stdout.write(emit(name).replace("v6_head_stream","v6_head_bounded")
                         if name == "rules" else emit(name))
