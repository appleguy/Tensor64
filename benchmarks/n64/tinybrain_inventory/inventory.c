#include "inventory.h"

#include <string.h>

static uint32_t le(const uint8_t *p, unsigned n)
{
    uint32_t value=0;
    for (unsigned i=0;i<n;++i)
        value |= (uint32_t)p[i]<<(8*i);
    return value;
}

static uint64_t le64(const uint8_t *p)
{
    return le(p,4) | ((uint64_t)le(p+4,4)<<32);
}

static uint64_t ceildiv(uint64_t n, uint32_t d)
{
    return n/d + (n%d!=0);
}

static bool valid_cluster(const struct inv_volume *v, uint32_t c)
{
    return c>=2 && c-2<v->clusters;
}

static uint32_t cluster_lba(const struct inv_volume *v, uint32_t c)
{
    return v->heap+(c-2)*v->spc;
}

static enum inv_rc fat_link(struct inv_scan *s, uint32_t c, uint32_t *next)
{
    uint32_t page=c/(INV_SECTOR/4);
    if (page>=s->fat_sectors)
        return INV_GEOMETRY;
    if (page!=s->fat_cached) {
        if (!s->read(s->ctx,s->v.fat+page,1,s->fat_page))
            return INV_READ;
        s->fat_cached=page;
    }
    *next=le(s->fat_page+(c%(INV_SECTOR/4))*4,4);
    if (s->v.type==INV_FAT32)
        *next &= UINT32_C(0x0fffffff);
    return INV_OK;
}

static bool eoc(const struct inv_volume *v, uint32_t next)
{
    return v->type==INV_EXFAT ? next==UINT32_MAX : next>=UINT32_C(0x0ffffff8);
}

static enum inv_rc bitmap_geometry(struct inv_scan *s)
{
    struct inv_volume *v=&s->v;
    const uint64_t bytes=ceildiv(v->clusters,8);
    const uint32_t sectors=(uint32_t)ceildiv(bytes,INV_SECTOR);
    if (v->bitmap<v->heap || (v->bitmap-v->heap)%v->spc ||
        (uint64_t)v->bitmap+sectors>s->end)
        return INV_GEOMETRY;

    const uint32_t first=(v->bitmap-v->heap)/v->spc+2;
    const uint32_t blocks=(uint32_t)ceildiv(sectors,v->spc);
    if (!valid_cluster(v,first) || blocks>v->clusters-(first-2))
        return INV_GEOMETRY;

    /* FatFs mounts only a contiguous bitmap in the first root cluster.
       Check the actual directory length and the extent needed by the scan. */
    bool found=false;
    const uint32_t root_lba=cluster_lba(v,v->root);
    for (uint32_t i=0;i<v->spc && !found;++i) {
        if (!s->read(s->ctx,root_lba+i,1,s->batch))
            return INV_READ;
        for (unsigned j=0;j<INV_SECTOR;j+=32) {
            const uint8_t *e=s->batch+j;
            if (!e[0])
                return INV_GEOMETRY;
            if (e[0]!=0x81)
                continue;
            if (e[1] || le(e+20,4)!=first || le64(e+24)!=bytes)
                return INV_GEOMETRY;
            found=true;
            break;
        }
    }
    if (!found)
        return INV_GEOMETRY;
    for (uint32_t i=0;i<blocks;++i) {
        uint32_t next;
        enum inv_rc rc=fat_link(s,first+i,&next);
        if (rc)
            return rc;
        if (i+1==blocks ? !eoc(v,next) : next!=first+i+1)
            return INV_GEOMETRY;
    }
    v->bitmap_sectors=sectors;
    return INV_OK;
}

enum inv_rc inv_geometry(struct inv_scan *s)
{
    struct inv_volume *v=&s->v;
    s->fat_cached=s->bit_cached=UINT32_MAX;
    if (v->type!=INV_FAT32 && v->type!=INV_EXFAT)
        return INV_UNSUPPORTED;
    if (!s->read(s->ctx,v->vol,1,s->batch))
        return INV_READ;

    const uint8_t *b=s->batch;
    uint32_t fat, heap, spc, clusters, root;
    uint64_t total;
    if (le(b+510,2)!=0xaa55)
        return INV_GEOMETRY;
    if (v->type==INV_EXFAT) {
        if (memcmp(b+3,"EXFAT   ",8) || b[108]!=9 || b[109]>16)
            return INV_GEOMETRY;
        /* This FatFs mount supports one FAT/bitmap. A dirty or media-failure
           flag precludes relying on the allocation metadata. */
        if (b[110]!=1 || (le(b+106,2)&7))
            return INV_UNSUPPORTED;
        total=le64(b+72);
        fat=le(b+80,4);
        s->fat_sectors=le(b+84,4);
        heap=le(b+88,4);
        clusters=le(b+92,4);
        root=le(b+96,4);
        spc=1u<<b[109];
        if (fat<24 || clusters>UINT32_C(0xfffffff5) ||
            (uint64_t)fat+s->fat_sectors>heap)
            return INV_GEOMETRY;
    } else {
        fat=le(b+14,2);
        s->fat_sectors=le(b+36,4);
        const unsigned copies=b[16];
        spc=b[13];
        total=le(b+19,2);
        if (!total)
            total=le(b+32,4);
        const uint64_t data=(uint64_t)fat+(uint64_t)s->fat_sectors*copies;
        if (le(b+11,2)!=INV_SECTOR || !spc || spc>128 || (spc&(spc-1)) ||
            !fat || (copies!=1 && copies!=2) || le(b+17,2) || le(b+22,2) ||
            le(b+42,2) || data>=total)
            return INV_GEOMETRY;
        /* The mounted FatFs follows FAT 0. Refuse differing active FAT. */
        if ((le(b+40,2)&0x80) && (le(b+40,2)&0x0f))
            return INV_UNSUPPORTED;
        heap=(uint32_t)data;
        clusters=(uint32_t)((total-heap)/spc);
        if (clusters<65525 || clusters>UINT32_C(0x0fffffee))
            return INV_GEOMETRY;
        root=le(b+44,4);
    }
    if (total>UINT64_C(0x100000000)-v->vol || !spc || !clusters ||
        (uint64_t)heap+(uint64_t)clusters*spc>total ||
        (uint64_t)s->fat_sectors*(INV_SECTOR/4)<(uint64_t)clusters+2 ||
        (uint64_t)v->vol+fat!=v->fat || (uint64_t)v->vol+heap!=v->heap ||
        spc!=v->spc || clusters!=v->clusters || root!=v->root ||
        !valid_cluster(v,root))
        return INV_GEOMETRY;
    s->end=(uint64_t)v->vol+total;
    return v->type==INV_EXFAT ? bitmap_geometry(s) : INV_OK;
}

static enum inv_rc bitmap_bit(struct inv_scan *s, uint32_t cluster, bool *set)
{
    const uint32_t index=cluster-2;
    const uint32_t page=index/(INV_SECTOR*8);
    if (page>=s->v.bitmap_sectors)
        return INV_GEOMETRY;
    if (page!=s->bit_cached) {
        if (!s->read(s->ctx,s->v.bitmap+page,1,s->bit_page))
            return INV_READ;
        s->bit_cached=page;
    }
    *set=(s->bit_page[(index/8)%INV_SECTOR] & (1u<<(index%8)))!=0;
    return INV_OK;
}

enum inv_rc inv_map_file(struct inv_scan *s, uint32_t first, uint64_t bytes,
                         bool no_fat_chain, struct inv_map *out)
{
    const struct inv_volume *v=&s->v;
    *out=(struct inv_map){0};
    if (!bytes)
        return first ? INV_GEOMETRY : INV_OK;
    const uint64_t sectors=ceildiv(bytes,INV_SECTOR);
    const uint64_t needed=ceildiv(sectors,v->spc);
    if (!valid_cluster(v,first) || needed>v->clusters ||
        (no_fat_chain && (v->type!=INV_EXFAT || needed>v->clusters-(first-2))))
        return INV_GEOMETRY;
    if (needed>UINT32_C(4194304))
        return INV_LIMIT;

    uint32_t current=first;
    uint64_t remaining=sectors;
    for (uint32_t i=0;i<needed;++i) {
        if (!valid_cluster(v,current))
            return INV_GEOMETRY;
        if (v->type==INV_EXFAT) {
            bool used;
            enum inv_rc rc=bitmap_bit(s,current,&used);
            if (rc || !used)
                return rc ? rc : INV_GEOMETRY;
        }

        const uint32_t lba=cluster_lba(v,current);
        const uint32_t count=remaining<v->spc ? (uint32_t)remaining : v->spc;
        struct inv_extent *last=out->count ? &out->extent[out->count-1] : NULL;
        if (last && (uint64_t)last->lba+last->sectors==lba) {
            if (UINT32_MAX-last->sectors<count)
                return INV_GEOMETRY;
            last->sectors+=count;
        } else {
            if (out->count==INV_MAX_EXTENTS)
                return INV_LIMIT;
            out->extent[out->count++]=(struct inv_extent){lba,count};
        }
        remaining-=count;
        if (no_fat_chain) {
            ++current;
        } else {
            uint32_t next;
            enum inv_rc rc=fat_link(s,current,&next);
            if (rc)
                return rc;
            if (i+1==needed && !eoc(v,next))
                return INV_GEOMETRY;
            current=next;
        }
    }
    return INV_OK;
}

enum inv_rc inv_free_space(struct inv_scan *s, struct inv_free *out)
{
    const struct inv_volume *v=&s->v;
    const bool bitmap=v->type==INV_EXFAT;
    const uint32_t per_sector=bitmap ? INV_SECTOR*8 : INV_SECTOR/4;
    const uint32_t first=bitmap ? 0 : 2;
    const uint32_t total=v->clusters+first;
    const uint32_t sectors=(uint32_t)ceildiv(total,per_sector);
    *out=(struct inv_free){.need=(uint32_t)ceildiv(INV_TARGET,v->spc*INV_SECTOR)};
    if (sectors>UINT32_C(2097152))
        return INV_LIMIT;

    const uint32_t base=bitmap ? v->bitmap : v->fat;
    uint32_t run=0, best_start=0, free=0, best=0;
    for (uint32_t page=0;page<sectors;) {
        const uint32_t count=sectors-page<INV_BATCH ? sectors-page : INV_BATCH;
        if (!s->read(s->ctx,base+page,count,s->batch))
            return INV_READ;
        uint64_t start=(uint64_t)page*per_sector;
        uint64_t end=start+(uint64_t)count*per_sector;
        if (end>total)
            end=total;
        for (uint64_t i=start<first ? first : start;i<end;++i) {
            const uint32_t pos=(uint32_t)(i-start);
            const bool used=bitmap ? (s->batch[pos/8] & (1u<<(pos%8)))!=0 :
                (le(s->batch+4*pos,4)&UINT32_C(0x0fffffff))!=0;
            if (used) {
                run=0;
            } else {
                ++free;
                if (++run>best) {
                    best=run;
                    best_start=(uint32_t)(i+3-first-run);
                }
            }
        }
        page+=count;
    }
    out->free=free;
    out->max=best;
    out->lba=best ? cluster_lba(v,best_start) : 0;
    return INV_OK;
}

bool inv_model_name(const char *name)
{
    const char *ext=strrchr(name,'.');
    if (!ext || ext==name)
        return false;
    ++ext;
    const size_t n=strlen(ext);
    /* .GGU is the 8.3 fallback when the long .GGUF name is missing. */
    if (n!=3 && n!=4)
        return false;
    const char *suffix="gguf";
    for (unsigned i=0;i<n;++i) {
        unsigned c=(unsigned char)ext[i];
        if (c>='A' && c<='Z')
            c+='a'-'A';
        if (c!=(unsigned)suffix[i])
            return false;
    }
    return true;
}

static bool begins(const char *name, const char *prefix)
{
    while (*prefix) {
        unsigned c=(unsigned char)*name++;
        if (c>='A' && c<='Z')
            c+='a'-'A';
        if (c!=(unsigned)*prefix++)
            return false;
    }
    return true;
}

/* Only report named project candidates at root. Inside project directories
   include any file with an accepted image length even if renamed. */
bool inv_candidate(const char *name, uint64_t bytes, bool root)
{
    if (root && !begins(name,"tinybrain") && !begins(name,"tb360") &&
        !begins(name,"t64") && !begins(name,"tensor64") && !begins(name,"haidass"))
        return false;
    return inv_model_name(name) || bytes==INV_TARGET ||
        bytes==UINT32_C(408867040) || bytes==UINT32_C(238510816);
}
