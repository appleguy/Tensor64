"""Require transport admission for each generated compound singleton."""
from resident_frequency_build import edit


def apply(unit, source):
    if unit.name == "v8_staged_file.c":
        source = edit(source, "static int jn_step(", """extern void jn_transport_grant(void *,uint32_t,uint32_t,void *);

static int jn_step(""")
        return edit(source, "        if (file->read_sectors(file->context,visit->lba,visit->sectors,file->scratch))",
                    """        jn_transport_grant(file->context,visit->lba,visit->sectors,file->scratch);
        if (file->read_sectors(file->context,visit->lba,visit->sectors,file->scratch))""")
    if unit.name != "native.c":
        return source
    if "static inline void v8c_roll_native(" not in source:
        raise ValueError("strict tickets require the reviewed LIST grant ABI")
    source = "#define V8C_ROLL_PLANNED 1\n"+source
    source = edit(source,"    v8c_roll_serial_begin(c,lba,sectors,source,hit);",
                         "    v8c_roll_serial_begin(c,lba,sectors,source,hit,ram);")
    source = edit(source,"    jc_run(JG_PAUSE,JG_PI_ISSUE);",
                         """    jc_run(JG_PAUSE,JG_PI_ISSUE);
    v8c_roll_fill(&controller,lba,bytes/512u,source,ram);""")
    return edit(source,"static const struct v8_staged_file file={",
                       """void jn_transport_grant(void *ctx,uint32_t lba,uint32_t sectors,void *ram)
{
    if (ctx!=&controller || ram!=scratch.payload) v8c_retain(&controller,267);
    v8c_roll_native(&controller,lba,sectors,ram);
}

static const struct v8_staged_file file={""")

# Author · packed-lowering · Codex GPT-6 · trial-r79.1
