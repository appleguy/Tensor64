"""Stream the pinned native decoder, staged file adapter and guest to the N64 SDK."""
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
N64=HERE.parent
CORE=N64/"tinybrain"
sys.path.insert(0,str(CORE))
from build_stream import SDK, remote

MAC="/Volumes/NVM/T64-build/tinybrain-staged-native-20261228"
NAME="tinybrain_staged_native"
REF="40d85b39bb65d07c73daabbc77a1f675a4dc1668"
TRANSPORT="defcd228bab15aeb1f6d56a07beb1e98f25faf1f"
CONTROLLER=REF
EXTRA={}

def mark_pwd0_arm(data):
    # Mark the successful arm paths without emitting instructions. The compiler
    # can inline the arm at more than one site, so make each label unique.
    marker = r'    __asm__ volatile("t64_pwd0_arm_verified_%=:" : : );'
    for check, after in (
        ('bool ok=(c->last_mode>>16)==0x5b06;', '        ++c->armed;'),
        ('if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,146);',
         '    if ((v8c_peek(c,V8C_MODE)>>16)!=0x5b06) v8c_retain(c,146);'),
        ('if (v8c_peek(c,V8C_MODE)>>16!=0x5b06) v8c_retain(c,251);',
         '    v8c_roll.setup=v8c_clock()-start;'),
        ('if (c->last_mode>>16!=GFS_ACK ||', '    v8c_roll.setup=v8c_clock()-start;'),
        ('if (gfs_legacy || c->last_mode>>16!=GFS_ACK ||',
         '    v8c_roll.setup=v8c_clock()-start;'),
    ):
        if check not in data:
            continue
        if check == after.strip():
            data = data.replace(after, after + "\n" + marker)
        elif after in data:
            data = data.replace(after, marker + "\n" + after)
    return data


def source(path):
    if path.parent==HERE or path in (CORE/"vocab.c", CORE/"vocab.h"):
        body=path.read_text()
    else:
        ref=TRANSPORT if path.name.startswith("v8_staged_file.") else REF
        if path.name=="v8_image_c.h":
            ref=CONTROLLER
        body=subprocess.check_output(["git","show",ref+":benchmarks/n64/"+path.relative_to(N64).as_posix()],
                                     cwd=N64,text=True)
    def include(match):
        if match[1] in EXTRA:
            return EXTRA[match[1]]
        for folder in (path.parent,CORE,N64):
            p=folder/match[1]
            if p.is_file():
                return source(p.resolve())
        return match[0]
    return re.sub(r'^#include "([^"]+)"$',include,body,flags=re.M)+"\n"


def build(*, direct=False, whole=False, mixed=False, adapt=None, link_inputs=None, prepare_embed=None):
    remote("mkdir","-p",MAC+"/build",directory=str(Path(MAC).parent))
    def mac(*args, **kwargs):
        remote(*args,directory=MAC,**kwargs)
    mac("test","!","-e",NAME+".z64")
    rules=(N64/"tinybrain_answer/Makefile").read_text().replace("tinybrain_answer",NAME)
    rules=rules.replace("TinyBrain Native Answer","TinyBrain Direct" if direct else "TinyBrain Staged Native")
    if direct:
        flags="-DTB_NATIVE_DIRECT" + (" -DV8C_WHOLE_NATIVE" if whole else "")
        rules=rules.replace("OBJECTS =", "CPPFLAGS += "+flags+"\nOBJECTS =", 1)
    if whole:
        rules=rules.replace("TinyBrain Direct","TinyBrain Whole")
    rules=rules[:rules.index("OBJECTS =")] + """
OBJECTS = $(addprefix build/,native.o v8_staged_file.o tinybrain.o vocab.o status.o sc64aux.o crash_recovery.o)
build/""" + NAME + """.elf: $(OBJECTS)
.PHONY: $(OBJECTS)
$(OBJECTS):
	$(N64_CC) $(CPPFLAGS) $(N64_CFLAGS) -fstack-usage -pipe -x c -c - -o $@
""" + rules[rules.index(NAME+".z64:"):rules.index(".DELETE_ON_ERROR:")]
    rules += """
	$(N64_OBJDUMP) -d $< > cpu.lst
	zhash $@ $<
	wc -c $@
	chmod a-w $@ $<
"""
    if direct or mixed:
        pack = "\t$(N64_TOOL) "
        arm_check = (
            "\t$(N64_GCCPREFIX_TRIPLET)nm --defined-only $< | "
            "awk '$$2 == \"t\" && $$3 ~ /^t64_pwd0_arm_verified_[0-9]+$$/ "
            "{ armed = 1 } END { exit !armed }' || "
            "{ echo 'PWD0 requires SC64 fast-mode arm readback' >&2; exit 1; }\n"
        )
        rules = rules.replace(pack, arm_check + pack, 1)
        rules = rules.replace("\t$(N64_GCCPREFIX_TRIPLET)nm -n", (
            "\t@test \"$$(od -An -N4 -tx1 $@ | tr -d '[:space:]')\" = 80371240 || "
            "{ echo 'Expected SC64 boot timing 80371240' >&2; exit 1; }\n"
            "\t$(N64_GCCPREFIX_TRIPLET)nm -n"
        ), 1)
    kernel=N64/"tinybrain_packed_kernels"
    if mixed:
        features="-DTB_PACKED_GATE -DTB_PACKED_EXECUTOR -DV8C_ENABLE_PACKED -DTB_PK_ENABLE_STRIP -DTB_PK_ENABLE_Q8"
        rules=rules.replace("TinyBrain Staged Native","TinyBrain Mixed")
        rules=rules.replace("OBJECTS =", "CPPFLAGS += "+features+"\nOBJECTS =",1)
        if NAME == "tinybrain_joint_whole_v6_q6d":
            rules=rules.replace("OBJECTS =", "CPPFLAGS += -DTB_NO_VOCAB_INDEX\nOBJECTS =",1)
        rules=rules.replace("crash_recovery.o)", "crash_recovery.o v8_executor.o v8_live_bind.o v8x_trace.o packed_kernels.o)")
        rules=rules.replace(".elf: $(OBJECTS)",".elf: $(OBJECTS) build/embed.o")
        rules+="\nbuild/"+NAME+".elf: LDFLAGS += --wrap=v8x_execute --wrap=tb_pk_project --wrap=tb_pk_drain\n"
        donor=(kernel/"Makefile").read_text()
        rules+=donor[donor.index("DONOR ="):donor.index("tinybrain_packed_kernels.z64:")]
        rules+=".PHONY: embed\n"+donor[donor.index("\nembed:"):donor.index("\nhost:")].replace("obj/embed.o","build/embed.o")+"\n"
    def make(*args, data=None):
        cmd = ("env","N64_INST="+SDK,"TMPDIR="+MAC+"/build","bash","-ec",
               'rules="$1"; shift; gmake -f <(printf "%s\\n" "$rules") "$@"',"staged",rules,*args)
        if link_inputs is not None and args[-1] == NAME+".z64":
            cmd = link_inputs(cmd, SDK)
        mac(*cmd, data=data)
    inputs=[HERE/"native.c",CORE/"v8_staged_file.c",CORE/"tinybrain.c",CORE/"vocab.c",
            N64/"common/t64_status.c",N64/"sc64aux.c",N64/"crash_recovery.c"]
    skip=[]
    if mixed:
        inputs.extend([CORE/"v8_executor.c",CORE/"v8_live_bind.c",CORE/"v8x_trace.c",
                       kernel/"packed_kernels.c"])
        assembly = kernel/"embed.S"
        if prepare_embed is not None:
            prepare_embed(remote, MAC, SDK)
        data = source(assembly)
        make("embed",data=adapt(assembly,data) if adapt else data)
        skip.extend(("-o","build/embed.o"))
    for unit in inputs:
        obj="build/"+("status" if unit.name=="t64_status.c" else unit.stem)+".o"
        data=source(unit)
        if adapt:
            data=adapt(unit,data)
        if direct and unit.name=="tinybrain.c":
            data += (HERE/"direct_grant.inc").read_text()
        if direct or mixed:
            data = mark_pwd0_arm(data)
        make(obj,data=data)
        skip.extend(("-o",obj))
    make(*skip,NAME+".z64")


def ares(tag="TBNV"):
    script=(N64/"v6_k3_stripe/ares.sh").read_text().replace(
        "/Volumes/NVM/T64-build/v6-k3-stripe-20261228",MAC).replace("v6_k3_stripe",NAME)
    script=script.replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1","TBNV,NO_CART,issued=0")
    script=script.replace("V6KV,END,","TBNV,NO_CART,").replace("V6KV,","TBNV,")
    subprocess.run(["bash","-ec",script.replace("TBNV",tag)],check=True)


if __name__=="__main__":
    {"build":build,"ares":ares}[sys.argv[1]]()
