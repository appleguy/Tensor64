#include "inventory.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

struct image {
    bool exfat, short_bitmap, fail;
    uint32_t vol, fat, heap, spc, clusters, bitmap;
    unsigned reads;
};

static void put(uint8_t *p, uint32_t word, unsigned n)
{
    for (unsigned i=0;i<n;++i)
        p[i]=(uint8_t)(word>>(8*i));
}

static uint32_t fat32_word(uint32_t c)
{
    if (c==0 || c==1 || c==2 || c==7 || c==20 || c==29 || c==130)
        return UINT32_C(0x0fffffff);
    if (c==27) return 28;
    if (c==28) return 29;
    if (c==18) return 20;
    if (c==21) return 18;
    if (c==30) return 31;
    if (c==31) return 30;
    if (c>=100 && c<=140 && c!=130)
        return UINT32_C(0xf0000000); /* Reserved high bits do not allocate. */
    return 0;
}

static bool read_image(void *ctx, uint32_t lba, unsigned count, void *dst)
{
    struct image *m=ctx;
    uint8_t *b=dst;
    assert(count>=1 && count<=INV_BATCH);
    m->reads+=count;
    if (m->fail)
        return false;
    for (unsigned i=0;i<count;++i,++lba,b+=INV_SECTOR) {
        memset(b,0,INV_SECTOR);
        if (lba==m->vol) {
            put(b+510,0xaa55,2);
            const uint32_t total=m->heap-m->vol+m->clusters*m->spc;
            if (m->exfat) {
                memcpy(b+3,"EXFAT   ",8);
                put(b+72,total,4);
                put(b+80,m->fat-m->vol,4);
                put(b+84,72,4);
                put(b+88,m->heap-m->vol,4);
                put(b+92,m->clusters,4);
                put(b+96,2,4);
                b[108]=9;
                b[109]=1;
                b[110]=1;
            } else {
                put(b+11,512,2);
                b[13]=(uint8_t)m->spc;
                put(b+14,m->fat-m->vol,2);
                b[16]=2;
                put(b+32,total,4);
                put(b+36,(m->heap-m->fat)/2,4);
                put(b+44,2,4);
            }
        } else if (m->exfat && lba==m->heap) {
            b[0]=0x81;
            put(b+20,4,4);
            put(b+24,m->short_bitmap ? 1 : (m->clusters+7)/8,4);
        } else if (m->exfat && lba>=m->bitmap && lba<m->bitmap+3) {
            memset(b,0xff,INV_SECTOR);
            for (uint32_t c=4090;c<8201;++c) {
                uint32_t n=c-2;
                if (n/(512*8)==lba-m->bitmap)
                    b[(n/8)%512]&=(uint8_t)~(1u<<(n%8));
            }
            if (lba==m->bitmap+2)
                b[511]=0; /* Outside cluster heap. */
        } else if (lba>=m->fat && lba<m->heap) {
            for (unsigned j=0;j<128;++j) {
                uint32_t c=(lba-m->fat)*128+j;
                uint32_t v=fat32_word(c);
                if (m->exfat)
                    v=c==4 ? 5 : c==5 || c==2 ? UINT32_MAX : 0;
                put(b+j*4,v,4);
            }
        } else {
            assert(!"unexpected sector, no payload reads permitted");
        }
    }
    return true;
}

static struct inv_scan make_scan(struct image *m)
{
    return (struct inv_scan){
        .read=read_image,.ctx=m,
        .v={.type=m->exfat?INV_EXFAT:INV_FAT32,.vol=m->vol,.heap=m->heap,
            .fat=m->fat,.bitmap=m->bitmap,.spc=m->spc,.clusters=m->clusters,.root=2}
    };
}

int main(void)
{
    struct image f={.vol=2048,.fat=2080,.heap=3112,.spc=8,.clusters=65536};
    struct inv_scan fat=make_scan(&f);
    assert(inv_geometry(&fat)==INV_OK);
    struct inv_map map;
    assert(inv_map_file(&fat,27,8193,false,&map)==INV_OK);
    assert(map.count==1 && map.extent[0].lba==3312 && map.extent[0].sectors==17);
    assert(inv_map_file(&fat,18,4097,false,&map)==INV_OK);
    assert(map.count==2 && map.extent[0].lba==3240 && map.extent[0].sectors==8);
    assert(map.extent[1].lba==3256 && map.extent[1].sectors==1);
    assert(inv_map_file(&fat,30,12288,false,&map)==INV_GEOMETRY); /* cycle */
    assert(inv_map_file(&fat,27,4096,false,&map)==INV_GEOMETRY); /* extra tail */
    assert(inv_map_file(&fat,0,0,false,&map)==INV_OK && map.count==0);
    assert(inv_map_file(&fat,4,UINT64_MAX,false,&map)==INV_GEOMETRY);
    struct inv_free fr;
    assert(inv_free_space(&fat,&fr)==INV_OK);
    uint32_t count=0,best=0,run=0;
    for (uint32_t c=2;c<f.clusters+2;++c) {
        if (fat32_word(c)&UINT32_C(0x0fffffff)) run=0;
        else { ++count; if (++run>best) best=run; }
    }
    assert(fr.free==count && fr.max==best && fr.lba==4144 && fr.need==58444);
    f.fail=true;
    assert(inv_free_space(&fat,&fr)==INV_READ && fr.free==0 && fr.max==0);
    f.fail=false;
    fat.v.heap++;
    assert(inv_geometry(&fat)==INV_GEOMETRY);
    fat.v.type=2;
    assert(inv_geometry(&fat)==INV_UNSUPPORTED);

    struct image x={.exfat=true,.vol=64,.fat=88,.heap=168,.spc=2,
                    .clusters=9000,.bitmap=172};
    struct inv_scan exfat=make_scan(&x);
    assert(inv_geometry(&exfat)==INV_OK);
    assert(inv_map_file(&exfat,6,1025,true,&map)==INV_OK);
    assert(map.count==1 && map.extent[0].lba==176 && map.extent[0].sectors==3);
    assert(inv_map_file(&exfat,4090,1,true,&map)==INV_GEOMETRY); /* bitmap says free */
    assert(inv_map_file(&exfat,9001,1025,true,&map)==INV_GEOMETRY);
    assert(inv_free_space(&exfat,&fr)==INV_OK);
    assert(fr.free==4111 && fr.max==4111 && fr.lba==8344 && fr.need==233776);
    x.short_bitmap=true;
    assert(inv_geometry(&exfat)==INV_GEOMETRY);
    assert(inv_model_name("TB360V8.GGUF") && inv_model_name("TB360.GGuf") &&
           inv_model_name("TB360V~1.GGU"));
    assert(!inv_model_name(".gguf") && !inv_model_name("CARD.SAV") &&
           !inv_model_name("TB360.GGUF.bak"));
    assert(inv_candidate("tb360V~1.ggu",32,true));
    assert(inv_candidate("TinyBrain.v8",INV_TARGET,true));
    assert(!inv_candidate("other.gguf",INV_TARGET,true));
    assert(!inv_candidate("T64.txt",12,true));
    assert(inv_candidate("unknown.bank",408867040,false));
    assert(inv_candidate("weights",238510816,false));
    assert(!inv_candidate("weights",239386335,false));
    printf("T64INV_HOST geometry=pass fat32=pass exfat=pass mapping=pass bounds=pass sectors=%u\n",
           f.reads+x.reads);
}
