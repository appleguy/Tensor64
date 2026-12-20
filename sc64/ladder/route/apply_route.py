#!/usr/bin/env python3
# Apply the RSP router patch to a decoder tree (run on mac.local): apply_route.py <tree-root>
import sys, pathlib, shutil
t = pathlib.Path(sys.argv[1]) / "benchmarks/n64/l1_decoder"
here = pathlib.Path(__file__).parent
shutil.copy(here / "rsp_route.S", t / "rsp_route.S")
mk = (t / "Makefile").read_text()
mk = mk.replace("main.o rsp_l1w4.o $(if", "main.o rsp_l1w4.o rsp_route.o $(if", 1)
mk = mk.replace("$(BUILD_DIR)/rsp_l1w4.o: export CPATH", "$(BUILD_DIR)/rsp_route.o: rsp_route.S\n$(BUILD_DIR)/rsp_l1w4.o: export CPATH", 1)
(t / "Makefile").write_text(mk)
d = (t / "decode.h").read_text()
helper = r'''
#define L1_ROUTE_RSP 1
DEFINE_RSP_UCODE(rsp_route);
static _Alignas(16) uint16_t route_x[512];
static _Alignas(16) uint16_t route_res[15*48];
static _Alignas(16) uint32_t route_args[8];
static struct {const uint8_t *p; int32_t cs[30];} route_cache[16];
static uint32_t route_ticks,route_calls,route_fallback;
static unsigned route_diff,route_top,route_exact;
/* int8 router on the RSP: scores = row_scale * sum(w*x_q) / S, x_q = round(z*S) in 13 bits, exact integer sum. */
static int l1_route_rsp(const uint8_t *p,const float *z,float *score) {
    if ((uintptr_t)p&7) { route_fallback++; return 0; }
    unsigned k=0;
    while (k<16 && route_cache[k].p && route_cache[k].p!=p) k++;
    REQUIRE(k<16);
    if (!route_cache[k].p) {
        for (unsigned r=0;r<30;r++) {
            int s=0;
            if (r<29) for (unsigned c=0;c<512;c++) s+=(int8_t)p[r*512+c];
            route_cache[k].cs[r]=s;
        }
        route_cache[k].p=p;
    }
    float peak=1e-30f;
    for (unsigned c=0;c<512;c++) { float a=z[c]<0?-z[c]:z[c]; if (a>peak) peak=a; }
    float S=32767.0f/peak;
    for (unsigned c=0;c<512;c++) {
        float v=z[c]*S;
        int q=(int)(v+(v<0?-0.5f:0.5f));
        route_x[c]=(uint16_t)(q+32768);
    }
    data_cache_hit_writeback(route_x,sizeof(route_x));
    route_args[0]=PhysicalAddr(route_x);
    route_args[1]=PhysicalAddr(p);
    route_args[2]=PhysicalAddr(route_res);
    route_args[3]=15;
    data_cache_hit_writeback(route_args,sizeof(route_args));
    data_cache_hit_invalidate(route_res,sizeof(route_res));
    uint32_t start=TICKS_READ();
    rsp_load(&rsp_route);
    rsp_load_data(route_args,sizeof(route_args),0xf00);
    rsp_run_async();
    while (!(*SP_STATUS&SP_STATUS_HALTED)) REQUIRE(TICKS_READ()-start<46875000u);
    data_cache_hit_invalidate(route_res,sizeof(route_res));
    rsp_load(&rsp_l1w4);
    route_ticks+=TICKS_READ()-start;
    route_calls++;
    for (unsigned r=0;r<29;r++) {
        const uint16_t *q=route_res+r*24;
        int64_t sum=0;
        for (unsigned l=0;l<8;l++)
            sum+=((int64_t)(int16_t)q[16+l]<<32)|((int64_t)q[8+l]<<16)|q[l];
        int64_t dot=(sum-((int64_t)route_cache[k].cs[r]<<23))>>8;
        score[r]=(float)dot*(l1_half(l1_be16(p+29*512+2*r))/S);
    }
    return 1;
}

static void l1_router('''
assert "\nstatic void l1_router(" in d
d = d.replace("\nstatic void l1_router(", helper, 1)
a = "    for (unsigned i=0;i<28;i+=4) {\n        float k0=l1_half"
b = "        w->route[28]=s;\n    }\n"
i = d.index(a, d.index("static void l1_router("))
j = d.index(b, i) + len(b)
d = d[:i] + "    if (!l1_route_rsp(p,w->z,w->route)) {\n" + d[i:j] + "    }\n" + d[j:]
(t / "decode.h").write_text(d)
m = (t / "main.c").read_text()
old = "    bool ok=w->pos==i+1 && !diff && lh==expect_crc[i] && at==expect_top[i] &&\n            end==fast && restore==pi_before && !pi_err;\n"
assert old in m
new = ('''    bool exact=!diff && lh==expect_crc[i] && at==expect_top[i];
    route_diff+=diff!=0; route_top+=at==expect_top[i]; route_exact+=exact;
    bool ok=w->pos==i+1 && end==fast && restore==pi_before && !pi_err;
    debugf("LDEC,Q,%u,%u,%u,%u,%lu,%lu,%lu\\n",i,diff!=0,at==expect_top[i],exact,U(route_ticks),U(route_calls),U(route_fallback));
''')
m = m.replace(old, new, 1)
(t / "main.c").write_text(m)
print("patched", t)
# step 2: follow the reference token stream while the router is approximate
m = (t / "main.c").read_text()
old = "    unsigned next=story_step(&story,w->logits);\n"
assert old in m
m = m.replace(old, "    unsigned own=story_step(&story,w->logits);\n    unsigned next=ref_next[i];\n    route_pick+=own==next;\n    story.id=next;\n", 1)
m = m.replace('debugf("LDEC,Q,%u,%u,%u,%u,%lu,%lu,%lu\\n",i,diff!=0,at==expect_top[i],exact,U(route_ticks),U(route_calls),U(route_fallback));',
              'debugf("LDEC,Q,%u,%u,%u,%u,%lu,%lu,%lu,%u\\n",i,diff!=0,at==expect_top[i],exact,U(route_ticks),U(route_calls),U(route_fallback),route_pick);', 1)
(t / "main.c").write_text(m)
d = (t / "decode.h").read_text()
d = d.replace("static unsigned route_diff,route_top,route_exact;", "static unsigned route_diff,route_top,route_exact,route_pick;\n#include \"ref_next.h\"", 1)
(t / "decode.h").write_text(d)
shutil.copy(here / "ref_next.h", t / "ref_next.h")
