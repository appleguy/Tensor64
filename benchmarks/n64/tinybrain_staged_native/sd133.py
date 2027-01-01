"""Opt-in groupf LIST streaming for the V6 rolling queue."""
from mixed_direct_build import edit


HELPERS = r"""
#define GFS_COLD __attribute__((noinline, noipa, section(".groupf.text")))

static GFS_COLD void gfs_settled(struct v8_image_c *c, unsigned reason)
{
    uint32_t start=v8c_clock();
    for (;;) {
        uint32_t status=v8c_peek(c,V8C_LIST);
        if ((status&(V8R_ON|V8R_BUSY|0x4000u))==0x4000u) return;
        if (v8c_clock()-start>TICKS_FROM_MS(1500)) v8c_retain(c,reason);
    }
}

static GFS_COLD void gfs_phase(struct v8_image_c *c)
{
    gfs_settled(c,251);
    v8c_poke(c,0x1fff005cu,0x00005d07u);
}

static GFS_COLD void v8c_roll_retry(struct v8_image_c *c,uint32_t raw)
{
    uint32_t start=v8c_clock();
    uint32_t bad=v8c_roll.head+(((raw>>16)-V8R_SLOT(v8c_roll.head))&63u);
    uint32_t left=v8c_roll.posted-bad;
    if (!(raw&V8R_ON) || (raw&V8R_BUSY) || (raw&63u)!=V8R_SLOT(v8c_roll.posted) ||
        !left || left>63u || v8r.errors || sc64aux_pi_reset_count()!=v8c_roll.epoch)
        v8c_retain(c,252);

    v8r.lba=v8r.job[bad&63u][3];
    v8r_sd_retries+=(v8c_peek(c,V8C_LIST)>>6)&127u;
    v8c_poke(c,V8C_LIST,0);
    gfs_settled(c,252);
    v8r.errors=1;
    v8r.slow=1;
    v8c_poke(c,V8C_MODE,GFS_MODE);
    if ((v8c_peek(c,V8C_MODE)>>16)!=GFS_ACK) v8c_retain(c,252);
    v8c_roll.refreshed=v8c_clock();
    v8c_poke(c,V8C_LIST,0x5dd25353u);
    if ((v8c_peek(c,V8C_LIST)&~GFS_FIELDS)!=V8R_ON) v8c_retain(c,252);
    v8c_roll.head=v8r.first=bad;
    for (uint32_t i=0;i<left;i++) {
        const uint32_t *job=v8r.job[(bad+i)&63u];
        for (uint32_t k=0;k<4;k++) v8c_poke(c,V8R_RING+16*i+4*k,job[k]);
    }
    v8c_poke(c,V8R_TAIL,left);
    v8r.ticks+=v8c_clock()-start;
}

static GFS_COLD void gfs_report(void)
{
    debugf(TAG ",SD133,rate3=%u,replays=%u,prearm_ticks=%u\n",
           gfs_rate3,(unsigned)v8r.errors,(unsigned)gfs_first_post);
}
"""


def apply(data):
    # Reuse the existing journal and absolute HEAD, including across a replay.
    data = edit(data, "V8R_START=0x5dd25353u, V8R_ECHO=0x80800000u,",
                "V8R_START=0x5dd45353u, V8R_ECHO=0x80000000u,")
    first = data.index("static void __attribute__((noinline)) v8c_roll_retry(")
    last = data.index("\n}\n", first) + len("\n}\n")
    data = data[:first] + """/* Status rate and hardware retries have independent semantics. */
#define GFS_FIELDS 0x00c01fc0u
#define GFS_MODE (v8r.errors ? 0x53430006u : 0x5343000eu)
#define GFS_ACK gfs_ack()
static inline unsigned gfs_ack(void) { return v8r.errors ? 0x5b06u : 0x5b0eu; }
static unsigned gfs_rate3;
static uint32_t gfs_armed_at,gfs_first_post;
static void v8c_roll_retry(struct v8_image_c *,uint32_t);
static void gfs_phase(struct v8_image_c *);
static void gfs_settled(struct v8_image_c *,unsigned);
static void gfs_report(void);
""" + data[last:]
    data = edit(data, "static inline int v8c_hp_start(",
                "static inline unsigned gfs_ack(void);\nstatic inline int v8c_hp_start(")
    data = edit(data, "if ((c->last_mode>>16)!=0x5b06) v8c_retain(c,224);",
                "if ((c->last_mode>>16)!=gfs_ack()) v8c_retain(c,224);")
    data = edit(data, "bool ok=(c->last_mode>>16)==0x5b06;", "bool ok=(c->last_mode>>16)==GFS_ACK;")
    data = edit(data, "if (!ok || (c->last_mode>>16)!=0x5b06 || sc64aux_pi_reset_count()!=c->epoch)",
                "if (!ok || (c->last_mode>>16)!=GFS_ACK || sc64aux_pi_reset_count()!=c->epoch)")
    first = data.index("static inline void v8c_roll_begin_pi(")
    last = data.index("static inline int v8_image_c_begin(", first)
    roll = data[first:last].replace("0x5b06", "GFS_ACK").replace("0x53430006", "GFS_MODE")
    roll = edit(roll, "    v8c_poke(c,V8C_MODE,GFS_MODE);\n    if (v8c_peek(c,V8C_MODE)>>16!=GFS_ACK) v8c_retain(c,251);",
                "    gfs_phase(c);\n    v8c_poke(c,V8C_MODE,GFS_MODE);\n    if (v8c_peek(c,V8C_MODE)>>16!=GFS_ACK) v8c_retain(c,251);")
    roll = roll.replace("~0x00001fc0u", "~GFS_FIELDS")
    roll = edit(roll, "    v8c_poke(c,V8C_LIST,V8R_START);",
                "    v8c_poke(c,V8C_LIST,V8R_START);\n    gfs_armed_at=v8c_clock();")
    roll = edit(roll, "    ++v8c_roll.posted;\n    v8c_poke(c,V8R_TAIL,V8R_SLOT(v8c_roll.posted));",
                "    if (!v8c_roll.posted) gfs_first_post=v8c_clock()-gfs_armed_at;\n"
                "    ++v8c_roll.posted;\n    v8c_poke(c,V8R_TAIL,V8R_SLOT(v8c_roll.posted));")

    first_wait = roll.index("    while (", roll.index("    v8c_poke(c,V8C_LIST,0);"))
    last_wait = roll.index("    v8c_roll.settle=", first_wait)
    roll = roll[:first_wait] + """    uint32_t off=v8c_clock();
    gfs_settled(c,257);
""" + roll[last_wait:]
    data = data[:first] + roll + data[last:]

    data = edit(data, """        uint32_t raw=v8c_read(V8C_LIST)&~0x00001fc0u,head=v8c_roll.head+(((raw>>16)-v8c_roll.head)&63u);
        vq_settle();
        if (__builtin_expect((raw&~0x0f3f8000u)==(V8R_ECHO|(v8c_roll.posted&63u)) && head<=v8c_roll.posted,1)) {
            v8c_roll.head=head;""", """        uint32_t raw=v8c_read(V8C_LIST);
        vq_settle();
        uint32_t head=v8c_roll.head+(((raw>>16)-V8R_SLOT(v8c_roll.head))&63u);
        if (__builtin_expect((raw&~(0x0f3f8000u|GFS_FIELDS))==(V8R_ON|V8R_SLOT(v8c_roll.posted)) &&
                             head<=v8c_roll.posted,1)) {
            gfs_rate3|=((raw>>22)&3u)==3u;
            v8c_roll.head=head;""")
    data = edit(data, "        if (again) v8c_retain(c,252);", """        if (again) {
            if (!(raw&0x70000000u)) v8c_retain(c,252);
            v8c_roll_retry(c,raw);
            return;
        }""")
    data = edit(data, """    const uint32_t entry=V8R_RING+(v8c_roll.posted&63u)*16u;
    vq_word(entry,((s->sectors-1u)<<4)|5u|VQ_JOIN);
    vq_word(entry+4,s->source-0x10000000u);
    vq_word(entry+8,s->sectors*512u);
    vq_word(entry+12,s->lba);
    vq_word(V8R_TAIL,(++v8c_roll.posted)&63u);""", """    const uint32_t entry=V8R_RING+V8R_SLOT(v8c_roll.posted)*16u;
    uint32_t *job=v8r.job[v8c_roll.posted&63u];
    job[0]=((s->sectors-1u)<<4)|5u|VQ_JOIN;
    job[1]=s->source-0x10000000u;
    job[2]=s->sectors*512u;
    job[3]=s->lba;
    vq_word(entry,job[0]);
    vq_word(entry+4,job[1]);
    vq_word(entry+8,job[2]);
    vq_word(entry+12,job[3]);
    ++v8c_roll.posted;
    vq_word(V8R_TAIL,V8R_SLOT(v8c_roll.posted));""")
    data = edit(data, "        if (c->last_mode>>16!=0x5b06) v8c_retain(c,292);",
                "        if (c->last_mode>>16!=GFS_ACK) v8c_retain(c,292);")
    # Start the empty LIST after lock and card initialization, before the
    # resident ROM validation reads and the reader/model configuration.
    data = edit(data, "static inline int v8_image_c_begin(",
                "static void jvs_begin(void);\nstatic inline int v8_image_c_begin(")
    preflight = """    mr_session(c,false);
    if (rom_there) rom_rows(41377u);
"""
    data = edit(data, preflight, "")
    data = edit(data, """    if (!v8c_command(c,'i',0,1) || !v8c_command(c,'i',0,2)) return v8c_fail(c,3);
    c->flags=v8c_peek(c,V8C_ARG1);
    if ((c->flags&7)!=7 || !v8c_mapping(c,&c->cfg_init)) return v8c_fail(c,4);""", """    unsigned error=0;
    if (!v8c_command(c,'i',0,1) || !v8c_command(c,'i',0,2)) error=3;
    else {
        c->flags=v8c_peek(c,V8C_ARG1);
        if ((c->flags&7)!=7 || !v8c_mapping(c,&c->cfg_init)) error=4;
    }
    if (!error) jvs_begin();
""" + preflight + "    if (error) return v8c_fail(c,error);")
    data = edit(data, "            jvs_begin();\n            if (v8c_roll.owner!=&controller)",
                "            if (v8c_roll.owner!=&controller)")
    data = edit(data, "(unsigned)v8r.lba,(unsigned)v8r.ticks);",
                "(unsigned)v8r.lba,(unsigned)v8r.ticks);\n    gfs_report();")
    return data + HELPERS


# Author · t64-guest · Codex GPT-6 · 01a2ce8a-6ce3-79c1-afe0-2b18dfdf0d1b
