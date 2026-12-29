/* Only the trace derivative includes this file. All times are low Count words
 * relative to the start of the second decode. No I/O inside the workload. */
enum { JT_Q,JT_K,JT_V,JT_O,JT_G,JT_U,JT_D,JT_H,JT_NATIVE,JT_ROLES };
enum { JT_SETUP,JT_ISSUE,JT_REDUCE,JT_FOLD,JT_RUN,JT_WAIT,JT_IN,JT_OUT,
       JT_DMA_WAIT,JT_PI,JT_PI_WAIT,JT_CACHE,JT_OP,JT_PROJECT,JT_SCAN };
enum { JT_CAP=3072 };
typedef struct { unsigned char role,slot; short layer; unsigned short job; } jt_key;
static struct jt_event {
    unsigned begin,end,bytes;
    jt_key key;
    unsigned short part;
    unsigned char kind,done;
} jt_events[JT_CAP];
static struct jt_bin { unsigned calls,bytes,ticks; } jt_bins[JT_ROLES][3];
static unsigned jt_used,jt_drop,jt_base,jt_phase,jt_overhead;
static jt_key jt_land[2],jt_current;
static unsigned jt_project_start;
unsigned jt_enabled, jt_sp;
static void jt_mark(unsigned phase,unsigned tick)
{
    jt_enabled=phase==3;
    if (jt_enabled) { jt_base=tick; jt_phase=phase; }
}
static inline unsigned jt_now(void)
{
    unsigned t;
    __asm__ volatile("mfc0 %0,$9" : "=r"(t) :: "memory");
    return t;
}

static void __attribute__((noinline)) jt_add(jt_key key,unsigned kind,unsigned part,
        unsigned bytes,unsigned start,unsigned end,unsigned done)
{
    if (jt_used==JT_CAP) { ++jt_drop; return; }
    jt_events[jt_used++]=(struct jt_event){start-jt_base,end-jt_base,bytes,key,part,kind,done};
}

void jt_record(unsigned kind,unsigned part,unsigned bytes,unsigned start,unsigned end,unsigned done)
{
    jt_add(jt_current,kind,part,bytes,start,end,done);
}

static void jt_operator(unsigned op,unsigned start,unsigned end)
{
    if (jt_enabled) jt_add((jt_key){op,3,-1,0},JT_OP,0,0,start,end,0);
}

void jt_prepare(unsigned role,int layer,unsigned start,unsigned end)
{
    static unsigned seen;
    unsigned bit=1u<<(role+(layer==1 ? 8 : 0));
    if ((layer==1 && role!=JT_D) || (seen&bit)) return;
    seen|=bit;
    jt_add((jt_key){role,3,layer,0},JT_SETUP,0,0,start,end,0);
}

static void jt_pi(void *ram,unsigned bytes,unsigned begin,unsigned clean,
                  unsigned issue,unsigned sent,unsigned claim,unsigned idle,unsigned done)
{
    unsigned slot=ram==hp_second ? 1 : ram==tbmd_packet() ? 0 : 2;
    jt_key k={JT_NATIVE,slot,-1,0};
    if (owner==3) {
        k.role=jva_role;
        k.layer=jv.layer;
        k.job=rq.visited%32u-(unsigned[]){0,12,16,20}[jva_role];
    } else if (owner==9) {
        k.role=JT_H;
        k.job=rh.visited;
    } else if (owner==5 || owner==7) {
        unsigned j=mr_wave.next%28, batch=mr_wave.next/28;
        k.role=j<16 ? JT_G+j%2 : JT_D;
        k.layer=mr_wave.layer;
        k.job=j<16 ? batch*8+j/2 : batch*12+j-16;
    }
    struct jt_bin *bin=&jt_bins[k.role][slot];
    ++bin->calls;
    bin->bytes+=bytes;
    bin->ticks+=clean-begin;
    if (slot<2) jt_land[slot]=k;
    bool sample=k.role==JT_H ? k.job==7 || k.job==8 :
                k.role<=JT_O ? k.layer==0 && k.job<2 :
                k.role<=JT_D && (k.layer==0 || (k.layer==1 && k.role==JT_D)) && !k.job;
    if (!sample) return;
    jt_add(k,JT_CACHE,0,bytes,begin,clean,0);
    jt_add(k,JT_ISSUE,0,bytes,issue,sent,0);
    jt_add(k,JT_PI,0,bytes,issue,idle,done);
    jt_add(k,JT_PI_WAIT,0,bytes,claim,idle,done);
}

void jt_enter(const void *packet)
{
    if (!jt_enabled) return;
    jt_key k=jt_land[packet==hp_second];
    jt_sp=k.role==JT_H ? k.job==7 :
        !k.job && (!k.layer || (k.layer==1 && k.role==JT_D));
    if (jt_sp) {
        jt_current=k;
        jt_kernel_reset();
        jt_project_start=jt_now();
    }
}
void jt_leave(void)
{
    if (jt_sp) jt_record(JT_PROJECT,0,0,jt_project_start,jt_now(),0);
    jt_sp=0;
}

static void jt_report(void)
{
    if (!jt_phase) return;
    static const char *const kinds[]={"CPU_SETUP","CPU_ISSUE","CPU_REDUCE","CPU_FOLD",
        "SP_LAUNCH_TO_OBSERVED_HALT","CPU_SP_WAIT","SP_DMA_IN","SP_DMA_OUT",
        "CPU_DMA_WAIT","PI_ISSUE_TO_OBSERVED_IDLE","CPU_PI_WAIT","CACHE_WBINV",
        "OP","PROJECT","HEAD_SCAN"};
    for (unsigned r=0;r<JT_ROLES;r++) for (unsigned s=0;s<3;s++) {
        struct jt_bin *v=&jt_bins[r][s];
        if (v->calls) debugf(TAG ",TCACHE,i=3,role=%u,slot=%u,calls=%u,bytes=%u,ticks=%u\n",
                             r,s,v->calls,v->bytes,v->ticks);
    }
    for (unsigned n=0;n<jt_used;n++) {
        const struct jt_event *e=&jt_events[n];
        debugf(TAG ",TRACE,i=3,kind=%s,role=%u,layer=%d,job=%u,part=%u,slot=%u,bytes=%u,start=%u,end=%u,done=%u\n",
            kinds[e->kind],e->key.role,(int)e->key.layer,e->key.job,e->part,e->key.slot,
            e->bytes,e->begin,e->end,e->done);
    }
    /* Reuse the emitted slots after handback, outside every reported phase. */
    unsigned rows=jt_used;
    jt_used=0;
    unsigned start=jt_now();
    for (unsigned j=0;j<64;j++) {
        unsigned t=jt_now();
        jt_record(JT_SETUP,j,0,t,jt_now(),0);
    }
    jt_overhead=jt_now()-start;
    debugf(TAG ",TMETA,i=3,hz=46875000,rows=%u,drop=%u,probe=%u,reps=64\n",rows,jt_drop,jt_overhead);
}
