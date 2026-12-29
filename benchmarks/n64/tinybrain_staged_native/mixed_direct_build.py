"""TBMG-derived serial packet landing with no native direct grant."""
import sys
import build
import mixed_build


def edit(data, needle, replacement):
    if data.count(needle)!=1:
        raise ValueError("unexpected TBMG source at "+needle)
    return data.replace(needle,replacement)


def packet_variant(unit,data):
    if unit.name=="tinybrain.c":
        return data+"""
#if !defined(TB_PACKED_EXECUTOR) || !defined(TB_PACKED_GATE) || defined(TB_PROJECT_AHEAD) || defined(TB_HEAD_CACHE)
#error TBMD requires the synchronous packed executor
#endif
_Static_assert(__alignof__(buffer)>=64 && sizeof buffer==0x19a00,"packet landing");
void *tbmd_packet(void) { return buffer; }
"""
    if unit.name!="native.c":
        return data
    # Preserve the sealed scratch guest, including its recorded MIX layout.
    start=data.index("static int read_packet(")
    stop=data.index("static int configure_mixed(",start)
    data=data[:start]+(build.HERE/"packet_direct.inc").read_text()+"\n"+data[stop:]
    data=edit(data,"v8_staged_bind_pair(&file,&packed)","bind_packets()")
    data=edit(data,"snap[i]=current;","snap[i]=current; landed_mark[i]=ready_count;")
    data=edit(data,"report_mixed(i);",'''report_mixed(i);
    debugf("TBMD,LAND,i=%u,packets=%u\\n",i,landed_mark[i+1]-landed_mark[i]);''')
    data=edit(data,"current.calls!=24","ready_count!=current.reads || current.calls!=24")
    return (data.replace("TBMG,","TBMD,").replace('"TBMG"','"TBMD"')
            .replace('"tbmg28"','"tbmd28"')
            .replace('"tinybrain_staged_mixed"','"tinybrain_staged_mixed_direct"'))


if __name__=="__main__":
    mixed_build.configure()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-mixed-direct-20261228"
    build.NAME="tinybrain_staged_mixed_direct"
    build.TRANSPORT="48ec684ea02c8f22f2e4d31ad80a667572c29e83"
    {"build":lambda:build.build(mixed=True,adapt=packet_variant),
     "ares":lambda:build.ares("TBMD")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
