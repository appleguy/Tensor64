"""Stream the pinned native b18 guest with a separate FAST model-sector adapter."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
ANSWER = "fc5852975257ec97d375715e6c7967afa9101bbb"
CORE = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
STAGE = "89b9183150ac794583ae4f6207e5e1708798fe44"
BASE = "06007f1a6ecf5e3454788372832817dad47a3098"
PROFILE = "b0bfe570b6ec468a30a1aa97aa1a33159269a9ef"
PIN = "/Volumes/NVM/T64-build/tinybrain-answer-fast-20261228"
ROM = "tinybrain_answer_fast.z64"


def blob(rev, name):
    return subprocess.check_output(["git", "show", f"{rev}:benchmarks/n64/{name}"],
                                   cwd=HERE, text=True)


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected pinned fragment {old!r}")
    return source.replace(old,new)


def part(source, first, last):
    return source[source.index(first):source.index(last)]


def include(path):
    return (HERE/path).read_text()


def fast_adapter(original_source):
    base=blob(BASE,"tinybrain_stage/main.c")
    enum=part(base,"enum {\n    SC_CMD","_Static_assert")
    stock=part(base,"static bool sc_idle","/* No writable")
    clock=part(base,"static inline __attribute__","static uint32_t pi_profile")
    profile=blob(PROFILE,"rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
    profile=profile[:profile.index("static const char *pipe_profile_mode(void)")]
    profile=once(profile,'#include "../common/t64_pi_profile.h"',
                 original_source(N64/"common/t64_pi_profile.h"))
    stage=blob(STAGE,"tinybrain_stage_fast/profile.inc")
    stage=part(stage,"/* The accepted","static bool identify_fast") + part(
        stage,"static __attribute__((noinline,noclone)) bool staged_pi","static void print_fast")
    stage=once(stage,"fast->mode.restored==boot","fast->mode.restored==profile_boot")
    return ('#include <cop0.h>\n' + include("policy.h") + enum + clock + stock +
            "#define count_read count\n" + profile +
            "struct stamps { uint32_t pi, join; };\n" + stage + include("transport.inc"))


def answer_source(source, original_source):
    for old,new in (
        ("int __wrap_cart_card_rd_dram(", fast_adapter(original_source) +
         "\nint __wrap_cart_card_rd_dram("),
        ("""    uint64_t begin = tick();
    int rc = __real_cart_card_rd_dram(dst, lba, count);
    account(count, tick() - begin, rc);
    return rc;""","    return measured_read(dst, lba, count, false);"),
        ("    int rc = __real_cart_exit();","    int rc = cleanup_blocked ? -1 : __real_cart_exit();"),
        ('    int rc = tb_sd_open("/T64/TB360V8.GGUF", TB_GGUF_BYTES);',
         '''    if (!transport_preflight())
        return -1;
    int rc = tb_sd_open("/T64/TB360V8.GGUF", TB_GGUF_BYTES);
    if (!rc)
        enable_transport();'''),
        ("    tb_sd_close();","    transport_cleanup_begin();\n    tb_sd_close();"),
        ("        reopen = cart_init();","        reopen = cleanup_blocked ? -1 : cart_init();"),
        ("        restored = released && !release && !reopen;\n    }",
         "        restored = released && !release && !reopen;\n    }\n    transport_cleanup_end();"),
        ("    bool ok = restored && (unsupported",
         '''    for (unsigned i = 0; i < 2; ++i) {
        const struct measure *m = &transport[i];
        emit("TBAF,READS,arm=%s,calls=%" PRIu64 ",sectors=%" PRIu64
             ",sd=%" PRIu64 ",errors=%" PRIu64 "\\n",
             i ? "fast" : "native", m->calls, m->sectors, m->sd, m->errors);
    }
    emit("TBAF,FAST,available=%u,restored=%u,error=%u,denied=%u\\n",
         fast_available, fast_restored, fast_error, denied);
    bool ok = restored && !fast_error && !denied && (unsupported'''),
    ):
        source=once(source,old,new)
    return source.replace("TBA,", "TBAF,").replace("tbans28","tbaf28").replace(
        '"tinybrain_answer"', '"tinybrain_answer_fast"')


def reader_source(source):
    return once(source,"    int rc = cart_card_rd_dram(dst, lba, sectors);",
                """    extern int tb_answer_model_sectors(void *, uint32_t, uint32_t, bool);
    int rc = tb_answer_model_sectors(dst, lba, sectors, dst != disk.bounce);""")


def donor():
    code=blob(ANSWER,"tinybrain_answer/run.py")
    code=code[:code.index('if __name__ == "__main__":')]
    code=once(code,'if path.parent == HERE:\n        lines = path.read_text().splitlines()',
              f'''if path.parent == HERE:
        lines = subprocess.check_output(
            ["git", "show", "{ANSWER}:benchmarks/n64/tinybrain_answer/" + path.name],
            cwd=N64, text=True).splitlines()''')
    rules=blob(ANSWER,"tinybrain_answer/Makefile").replace("tinybrain_answer","tinybrain_answer_fast")
    rules=once(rules,'N64_ROM_TITLE = "TinyBrain Native Answer"',
               'N64_ROM_TITLE = "TinyBrain FAST"\nN64_ROM_SAVETYPE =')
    rules=once(rules,"--wrap=debug_assert_func_f","--wrap=debug_assert_func_f --wrap=disk_write "
               "--wrap=disk_ioctl --wrap=cart_card_wr_dram --wrap=cart_card_wr_cart")
    code=once(code,'rules = (HERE / "Makefile").read_text()', f"rules = {rules!r}")
    code=once(code,'data=source(unit)', 'data=variant_source(unit)')
    code=once(code,'mac("test", "!", "-e", "tinybrain_answer.z64")',
              f'mac("sh", "-ec", "test ! -e {ROM} || test -w {ROM}")')
    code=code.replace("/Volumes/NVM/T64-build/tinybrain-answer-20261228",PIN)
    code=code.replace("tinybrain_answer.z64",ROM)
    code=code.replace('"build/tinybrain_answer.elf"', '"build/tinybrain_answer_fast.elf"')
    code=code.replace('"tinybrain_answer")', '"tinybrain_answer_fast")')
    code=code.replace("TBA,", "TBAF,")
    scope={"__name__":"native_answer_donor","__file__":str(N64/"tinybrain_answer/run.py")}
    exec(code,scope)

    def variant_source(path):
        source=scope["source"](path)
        if path == scope["UNITS"]["answer.o"]:
            return answer_source(source,scope["source"])
        if path == scope["UNITS"]["sd_reader.o"]:
            return reader_source(source)
        return source

    scope["variant_source"]=variant_source
    return scope


def main(mode):
    if mode == "host":
        source=include("test_transport.c")
        source=once(source,'#include "policy.h"',include("policy.h"))
        source=once(source,'#include "../tinybrain/sectors.h"',blob(CORE,"tinybrain/sectors.h"))
        subprocess.run(["fleet-ssh","-C","/Volumes/NVM/T64-build","mac.local",
                        "mkdir","-p",f"{PIN}/build"],check=True)
        command="clang -std=c11 -g -O1 -Wall -Wextra -Werror -fsanitize=address,undefined " \
                "-fno-sanitize-recover=all -x c - -o build/test_transport && ./build/test_transport"
        subprocess.run(["fleet-ssh","-C",PIN,"mac.local","bash","-ec",command],
                       input=source,text=True,check=True)
    elif mode == "build":
        if subprocess.check_output(["git","status","--porcelain","--","."],cwd=HERE):
            raise SystemExit("Commit the scoped source before building.")
        rev=subprocess.check_output(["git","log","-1","--format=%H","--","."],cwd=HERE,text=True).strip()
        print(f"answer_fast_source={rev} answer={ANSWER} core={CORE} stage={STAGE}",flush=True)
        donor()["build"]()
    elif mode == "ares":
        donor()["ares"]()
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
