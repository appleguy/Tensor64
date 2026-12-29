"""b10, four experts and up to eleven actual decisions on either resident policy."""
import re
import sys
import build
from resident_expert_build import expert, configure, check_lookup, edit
from resident_frequency_build import by_count

PROMPT=(31899,4,25,4951,276,14910,305,272,5607,4831,31930,279,608,
        12575,3303,297,10478,621,2866,31957,25,7,25,5,25)
TARGETS={"TB10":"b10","TBF0":"b10_frequency"}


def adapt(unit,data,tag):
    data=expert(unit,data)
    if unit.name!="native.c":
        return data
    if tag=="TBF0":
        data=by_count(data)
    i=data.index("static const int prompt[]={")
    j=data.index("};",i)
    data=data[:i]+"static const int prompt[]={"+",".join(map(str,PROMPT))+data[j:]
    for key in ("mark","resident_mark","attention_mark","extra","snap","landed_mark"):
        # Rename only the array declarations, never a subscript in a report.
        data,n=re.subn(r"\b"+key+r"\[6\]",key+"[14]",data)
        if n!=1:
            raise ValueError(key)
    for key in ("clocks","rx_used","rx_count"):
        data=edit(data,key+"[5]",key+"[13]")
    if data.count("rh.phase>4")!=4 or data.count("tokens[3]")!=2:
        raise ValueError("unexpected series bounds")
    data=data.replace("rh.phase>4","rh.phase>12").replace("tokens[3]","tokens[11]")
    data=data.replace("decode_three","decode_b10").replace("b18","b10")
    data=edit(data,"*steps<3","*steps<11")
    data=edit(data,"prompt[0]==23","prompt[0]==25")
    data=edit(data,"tb_prompt_step(prompt,23)","tb_prompt_step(prompt,25)")
    data=edit(data,"(254+12*steps)","(276+12*steps)")
    data=edit(data,"END,prompt=23","END,prompt=25")
    data=edit(data,"t1=%d,t2=%d,t3=%d,", "".join(f"t{i+1}=%d," for i in range(11)))
    data=edit(data,"tokens[0],tokens[1],tokens[2],","".join(f"tokens[{i}]," for i in range(11)))
    return (data.replace("TBRX,",tag+",").replace('"TBRX"',f'"{tag}"')
            .replace('"tbrx28"',f'"{tag.lower()}28"')
            .replace('"tinybrain_staged_resident_expert"',f'"tinybrain_staged_resident_{TARGETS[tag]}"'))


if __name__=="__main__":
    tag=sys.argv[1]
    name=TARGETS[tag]
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-"+name.replace("_","-")+"-20261228"
    build.NAME="tinybrain_staged_resident_"+name
    build.build(mixed=True,adapt=lambda unit,data:adapt(unit,data,tag))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
