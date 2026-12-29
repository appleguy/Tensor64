"""Exercise the physical-build controller transformations on the register mock."""
import re
import build
import resident_expert_build
from resident_frequency_build import by_count
from resident_build import backend, configure, check_lookup, edit
from resident_attention_build import extend


def model(attention):
    # Keep the firmware register mock. Check the stage destination and each
    # later PI source independently, without assuming a stage for warm hits.
    text=(build.CORE/"test_v8_image_c.c").read_text().split("static void transfer(")[0]
    text=text.replace('#include "v8_staged_file.h"', '')
    text=edit(text,'#include "v8_image_c_list.h"',re.sub(r'^#include ".*"$','',
                 (build.CORE/"v8_image_c_list.h").read_text(),flags=re.M))
    body=backend(build.source(build.CORE/"v8_image_c.h"))
    body=extend(body) if attention else body+"\nstatic unsigned owner;"
    text=edit(text,'#include "v8_image_c.h"',body+"\nstatic unsigned expected, length;")
    guard="a==RH_CART-4 || a==RH_END || "
    if attention:
        guard+="a==RQ_CART-4 || a==RQ_END || "
    text=edit(text,"default: assert(a==V8C_CART","default: assert("+guard+"a==V8C_CART")
    text=edit(text,"arg0==V8C_CART","arg0==expected")
    text=edit(text,"src==V8C_CART","src==expected")
    text=text.replace("n==staged*512","n==length*512 && (rh.phase==1 ? staged==length : !staged)")
    main=(build.HERE/"resident_model.inc").read_text()
    if attention:
        text=resident_expert_build.backend(text)
        text=edit(text,"default: assert(a==RH_CART-4", """default:
        for (unsigned j=0;j<RX_SLOTS;j++)
            if (a==rx_base[j]-4 || a==rx_base[j]+RX_MAX) return 11;
        assert(a==RH_CART-4""")
        text=text.replace("rh.phase==1 ? staged==length", "(rh.phase==1 || expected==V8C_CART) ? staged==length")
        text+=build.source(build.CORE/"v8_executor.h")
        text+=(build.HERE/"expert_plan.inc").read_text()
        text+=(build.HERE/"expert_model.inc").read_text()
        main=edit(main,"    printf(","    test_experts();\n    printf(")
    return text+main


if __name__=="__main__":
    configure("all")
    check_lookup()
    for attention,frequency in ((False,False),(True,False),(True,True)):
        image="v8-resident-model-20261228"
        base="/Volumes/NVM/T64-build"
        flags=["-DV8C_ENABLE_PACKED"]+(["-DWITH_QKVO"] if attention else [])
        data=model(attention)
        if frequency:
            flags.append("-DALL_FREQUENCIES")
            data=by_count(data)
        print("TBRF" if frequency else "TBRX + TBRQ" if attention else "TBRH",flush=True)
        build.remote("env","TMPDIR="+base,"clang","-std=c11","-fsanitize=address,undefined",
                     *flags,"-x","c","-","-o",image,directory=base,data=data)
        try:
            build.remote("./"+image,directory=base)
        finally:
            build.remote("rm","--",image,directory=base)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
