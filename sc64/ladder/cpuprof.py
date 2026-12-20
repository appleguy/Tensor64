# Add per-stage CPU timers to a copy of the decoder sources. usage: cpuprof.py <l1_decoder dir>
import sys, re
d = sys.argv[1] + '/'
def sub(f, a, b):
    s = open(d+f).read(); assert s.count(a) == 1, (f, a); open(d+f, 'w').write(s.replace(a, b))
def body(f, head, n):
    s = open(d+f).read(); i = s.index(head); j = s.index('{\n', i) + 2
    open(d+f, 'w').write(s[:j] + f'    PROF({n});\n' + s[j:])
sub('decode.h', '#define REQUIRE(c)', '''static uint32_t prof[16];
typedef struct {unsigned slot; uint32_t t;} prof_t;
static inline void prof_end(prof_t *p) {prof[p->slot]+=TICKS_READ()-p->t;}
#define PROF(i) prof_t prof_scope __attribute__((cleanup(prof_end)))={i,TICKS_READ()}
#define REQUIRE(c)''')
body('rsp_backend.h', 'static void prepare(', 0)
sub('rsp_backend.h', '''        for (unsigned i=0;i<count*32;i++) {
            int y''', '''        PROF(1);
        for (unsigned i=0;i<count*32;i++) {
            int y''')
sub('decode.h', '''        float peak=l1_peak(x,m->cols);''', '''        PROF(2);
        float peak=l1_peak(x,m->cols);''')
body('decode.h', 'static inline void l1_norm(', 3)
body('decode.h', 'static void l1_rope(', 4)
body('attention.h', 'static void l1_append(', 5)
body('decode.h', 'static void l1_router(', 6)
sub('decode.h', '''    for (unsigned i=0;i<tensors[ids[0]].rows;i++)
        w->g[i]=(w->g[i]/(1.0f+x5v6_expf(-w->g[i])))*w->u[i];''', '''    {PROF(7); for (unsigned i=0;i<tensors[ids[0]].rows;i++)
        w->g[i]=(w->g[i]/(1.0f+x5v6_expf(-w->g[i])))*w->u[i];}''')
body('attention.h', 'static void l1_bridge(', 8)
body('attention.h', 'static void l1_unpack(', 9)
sub('attention.h', '''            float *q=w->q+128*h+64*r;''', '''            PROF(10);
            float *q=w->q+128*h+64*r;''')
body('decode.h', 'static void l1_embed(', 11)
body('decode.h', 'static inline void l1_residual(', 12)
body('attention.h', 'static inline void l1_sync_pair(', 13)
sub('main.c', '''    pi_issue=pi_wait=0;''', '''    pi_issue=pi_wait=0;
    memset(prof,0,sizeof prof);''')
sub('main.c', '''    debugf("LDEC,W,''', '''    debugf("LDEC,C,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\\n",i,U(prof[0]),U(prof[1]),U(prof[2]),U(prof[3]),U(prof[4]),U(prof[5]),U(prof[6]),U(prof[7]),U(prof[8]),U(prof[9]),U(prof[10]),U(prof[11]),U(prof[12]),U(prof[13]));
    debugf("LDEC,W,''')
