/* HOST verification core for the nonexecuted N3 playback packet.
 * Files only. No libcart, MMIO, upload, SD-device access or hardware timing.
 * Big-endian wire decoding is explicit, independent of the Python generator.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *why) { fprintf(stderr, "REJECT: %s\n", why); exit(1); }
static void readn(FILE *f, void *p, size_t n) { if (fread(p, 1, n, f) != n) die("truncated packet/image"); }
static uint32_t u32(FILE *f) {
    uint8_t b[4]; readn(f,b,4);
    return (uint32_t)b[0]<<24 | (uint32_t)b[1]<<16 | (uint32_t)b[2]<<8 | b[3];
}
static uint64_t smix(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x>>30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x>>27)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x>>31);
}
static uint32_t hashrow(const uint32_t ctx[3], unsigned order, unsigned head, uint32_t rows) {
    uint64_t base = smix((uint64_t)(order<<8) ^ head);
    uint32_t m[4], h=0;
    for (unsigned j=0;j<=order;j++) { base=smix(base+j); m[j]=(uint32_t)base|1; }
    for (unsigned j=0;j<order;j++) h ^= ctx[3-order+j]*m[j];
    h ^= h>>15; h *= m[order]; h ^= h>>13;
    return h % rows;
}
static int prime(uint32_t n) {
    if(n<2) return 0;
    for(uint32_t d=2;(uint64_t)d*d<=n;d++) if(n%d==0) return 0;
    return 1;
}

typedef struct { uint8_t pre[16], data[512], post[16]; } Sector;
typedef struct { uint8_t pre[16], data[272], post[16]; } Rows;
static void guards(const uint8_t *p, size_t n) { for(size_t i=0;i<n;i++) if(p[i]!=0xC7) die("guard failure"); }

static void sector_read(FILE *f, const uint32_t *index, uint32_t count, uint32_t lba, Sector *out) {
    uint32_t lo=0, hi=count;
    while(lo<hi) { uint32_t m=lo+(hi-lo)/2; if(index[m]<lba) lo=m+1; else hi=m; }
    if(lo==count || index[lo]!=lba) die("unprovisioned sparse sector");
    if(fseek(f,16L+(long)lo*516L+4L,SEEK_SET)) die("seek");
    readn(f,out->data,512);
    guards(out->pre,16); guards(out->post,16);
}

int main(int argc,char **argv) {
    if(argc!=3) { fprintf(stderr,"usage: packet_verify layout.packet layout.sectors\n"); return 2; }
    FILE *p=fopen(argv[1],"rb"), *s=fopen(argv[2],"rb");
    if(!p||!s) die("open");
    char magic[8]; readn(p,magic,8); if(memcmp(magic,"N3PCKT01",8)) die("packet magic");
    uint32_t version=u32(p), layout=u32(p), vocab=u32(p), fixtures=u32(p), tokens=u32(p), nrows=u32(p);
    if(version!=1||layout>1||vocab!=16384||fixtures!=4||!tokens||tokens>1000000||nrows!=tokens*8) die("header");
    uint32_t sizes[8], bases[8], expected_base=8192;
    for(unsigned i=0;i<8;i++) { sizes[i]=u32(p); if(!prime(sizes[i])) die("nonprime table size"); }
    for(unsigned i=0;i<8;i++) {
        bases[i]=u32(p); if(bases[i]!=expected_base) die("table base");
        expected_base += layout ? (sizes[i]+14)/15 : (sizes[i]*34+511)/512;
    }
    readn(s,magic,8); if(memcmp(magic,"N3SECT01",8)||u32(s)!=1) die("sector magic/version");
    uint32_t nsector=u32(s); if(!nsector||nsector>1000000) die("sector count");
    uint32_t *index=malloc(nsector*sizeof(*index)); if(!index) die("malloc");
    for(uint32_t i=0;i<nsector;i++) {
        index[i]=u32(s); if(i && index[i]<=index[i-1]) die("sector index not increasing");
        if(fseek(s,512,SEEK_CUR)) die("sector seek");
    }
    if(fgetc(s)!=EOF) die("trailing sector bytes");
    uint32_t ctx[3]={vocab,vocab,vocab}, previous_fixture=UINT32_MAX, previous_pos=0;
    uint64_t now=0, reads=0, crossings=0, misses=0, max_late=0, checked=0;
    for(uint32_t i=0;i<tokens;i++) {
        uint32_t fixture=u32(p),pos=u32(p),token=u32(p),release=u32(p),deadline=u32(p);
        if(fixture>=fixtures||token>=vocab||deadline<release) die("token descriptor");
        if(fixture!=previous_fixture) {
            if(pos!=0 || (previous_fixture!=UINT32_MAX && fixture!=previous_fixture+1)) die("fixture order");
            ctx[0]=ctx[1]=ctx[2]=vocab; now=0;
        } else if(pos!=previous_pos+1) die("position order");
        previous_fixture=fixture; previous_pos=pos;
        ctx[0]=ctx[1];ctx[1]=ctx[2];ctx[2]=token;
        if(now<release) now=release;
        Rows rows; memset(&rows,0xC7,sizeof rows);
        Sector sector; memset(&sector,0xC7,sizeof sector);
        for(unsigned t=0;t<8;t++) {
            uint32_t table=u32(p),row=u32(p),lba=u32(p),off=u32(p);
            uint8_t expected[34];readn(p,expected,34);
            if(table!=t||row>=sizes[t]||row!=hashrow(ctx,t/4+2,t%4,sizes[t])) die("hash identity");
            uint32_t addr=layout ? row/15*512+row%15*34 : row*34;
            if(lba!=bases[t]+addr/512||off!=addr%512) die("layout address");
            unsigned first=512-off; if(first>34) first=34;
            sector_read(s,index,nsector,lba,&sector); reads++; now++;
            memcpy(rows.data+t*34,sector.data+off,first);
            if(first<34) {
                sector_read(s,index,nsector,lba+1,&sector); reads++; now++; crossings++;
                memcpy(rows.data+t*34+first,sector.data,34-first);
            }
            guards(rows.pre,16); guards(rows.post,16);
            if(memcmp(rows.data+t*34,expected,34)) die("wrong row kills layout");
            checked++;
        }
        if(now>deadline) { misses++; if(now-deadline>max_late) max_late=now-deadline; }
        if(now<deadline) now=deadline; /* One row staging slot retained until consumer. */
    }
    if(fgetc(p)!=EOF) die("trailing packet bytes");
    printf("{\"label\":\"HOST correctness / ANALYTIC unit deadlines\",\"rows_checked\":%llu,"
           "\"sector_reads\":%llu,\"row_crossings\":%llu,\"wrong_rows\":0,\"guard_failures\":0,"
           "\"consumer_misses\":%llu,\"max_lateness_units\":%llu,\"physical_execution\":false}\n",
           (unsigned long long)checked,(unsigned long long)reads,(unsigned long long)crossings,
           (unsigned long long)misses,(unsigned long long)max_late);
    free(index); fclose(p); fclose(s); return 0;
}
