"""Stream the immutable V6S consumer and V6P ROM transport into a new target."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
STREAM = "3b199b971ffd6a2e25cef732400bac8a380ecebc"
PI = "c75fc05de2c858acd420861f878965d1772845d2"
COUNT = "8e8f8e8de95de2f7108ef13ee84cef6477397c1e"


def blob(pin, name):
    return subprocess.check_output(
        ["git","cat-file","blob",f"{pin}:benchmarks/n64/{name}"],cwd=HERE,text=True)


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"ambiguous pinned fragment: {old}")
    return src.replace(old,new)


def original(directory, pin, files, name):
    for f in files:
        if (BENCH/directory/f).read_text() != blob(pin,f"{directory}/{f}"):
            raise ValueError(f"{directory}/{f} differs from its pin")
    return subprocess.check_output([sys.executable,"-B","emit.py",name],cwd=BENCH/directory,text=True)


def support(name):
    return original("v6_consumer_pi",PI,("emit.py",),name).replace("V6P,IMAGE,","V6B,IMAGE,")


def stream():
    src = original("v6_consumer_stream",STREAM,("emit.py","guest.inc","layout.h"),"guest")
    marker = '{"gate4",64,3,1,false}'
    src = once(src,marker,marker+', {"up4",64,3,1,false}')
    src = once(src,"static uint32_t pattern(unsigned row", "static uint32_t fixture_salt;\n\nstatic uint32_t pattern(unsigned row")
    src = once(src,"(j + 7)*0x9e3779b9u ^ salt;","(j + 7)*0x9e3779b9u ^ salt ^ fixture_salt;")
    return once(src,"shapes=3,raw=768,logits=192","shapes=4,raw=1152,logits=256")


def guest():
    src = stream()
    begin = src.index("static __attribute__((noreturn)) void finish(")
    leave = src.index("static __attribute__((noinline)) void wait_slow",begin)
    src = src[:begin]+"static void fail(const char *) __attribute__((noreturn));\n"+src[leave:]
    src = src[:src.index("static void log_dmem(")]
    prefix = "\n".join(support("sdk/"+f) for f in ("crash_recovery.h","common/t64_status.h","sc64aux.h"))
    profile = support("sdk/rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
    stamps = blob(COUNT,"v6_consumer_count/count.h").split("typedef struct { unsigned raw, early",1)[0]
    return (prefix+"\n"+src+"\n#define count_read count\n#define REPORT debugf\n"+profile+
            "\n"+stamps+"\n"+(HERE/"geometry.h").read_text()+"\n"+(HERE/"guest.inc").read_text()+"\n#endif\n")


def host():
    return ("#define main core_main\n"+stream().split("\n#else\n",1)[0]+"\n#endif\n#undef main\n"+
            (HERE/"geometry.h").read_text()+"\n"+(HERE/"carrier.inc").read_text())


if __name__ == "__main__":
    name=sys.argv[1]
    if name == "guest":
        print(guest())
    elif name == "host":
        print(host())
    elif name == "rules":
        print(support("rules").replace("v6_consumer_pi","v6_bank_pi").replace("T64 V6 Consumer PI","T64 V6 Bank PI"))
    else:
        print(support(name))
