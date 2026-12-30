/* One Count domain. The SD and PI observations are upper bounds on completion.
 * No USB calls until jl_close has completed. Zero is reserved for CPU context. */
enum { JE_CAP = 131072 };
static struct je_record { unsigned when, value, code; } je_buffer[JE_CAP] __attribute__((aligned(64)));
_Static_assert(sizeof(struct je_record)==12, "event width");
static unsigned je_n,je_drop,je_base,je_ticks,je_wrap,je_max,je_group,je_sd[64];
unsigned je_live,je_job;
static inline unsigned je_now(void)
{
    unsigned t;
    __asm__ volatile("mfc0 %0,$9" : "=r"(t) :: "memory");
    return t;
}

static void je_emit(unsigned id,unsigned kind,unsigned arg,unsigned t,unsigned val)
{
    if (!je_live) return;
    if (je_n==JE_CAP || id>65535 || arg>255) { ++je_drop; return; }
    je_buffer[je_n++]=(struct je_record){t-je_base,val,id<<16 | kind<<8 | arg};
}

void je_record(unsigned kind,unsigned arg,unsigned t,unsigned val)
{
    je_emit(je_job,kind,arg,t,val);
}

void je_native(unsigned kind,unsigned req)
{
    if (!je_live) return;
    if (kind==2) je_job=++je_max;
    je_record(kind,0,je_now(),req);
    if (kind==11) je_job=0;
}

static void je_report(void)
{
    static const char map[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char buf[24*16+1];
    for (unsigned i=0;i<je_n;i+=24) {
        unsigned count=je_n-i<24?je_n-i:24;
        const unsigned char *p=(const unsigned char *)(je_buffer+i);
        unsigned n=0;
        for (unsigned j=0;j<count*12;j+=3) {
            unsigned v=(unsigned)p[j]<<16 | (unsigned)p[j+1]<<8 | p[j+2];
            buf[n++]=map[v>>18]; buf[n++]=map[v>>12&63];
            buf[n++]=map[v>>6&63]; buf[n++]=map[v&63];
        }
        buf[n]=0;
        debugf("TBDS,EV,n=%u,d=%s\n",i,buf);
    }
    debugf("TBDS,EVMETA,i=2,hz=46875000,rows=%u,drop=%u,wrap=%u,base=%u,ticks=%u\n",
           je_n,je_drop,je_wrap,je_base,je_ticks);
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1 */
