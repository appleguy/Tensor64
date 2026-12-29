/* Include after the generated pass_n1 reader, or compile as the capture driver. */
#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static int live_site;
static unsigned position;
static void traced(const char *name, uint32_t crc);
#ifdef N1_LIVE_ROUTES
static void live_route(int layer, int site, const int16_t *ids);
#define N1_ROUTE(layer, site, ids) live_route(layer, site, ids)
#define N1_HOST_ACTIVATION
#endif
#define N1_TOKEN
#define N1_SITE(i) (live_site=(i))
#define N1_TRACE(name, crc) traced(name, crc)
#include "n1.h"

static const uint8_t *rows;
static size_t rows_bytes;
#ifndef N1_FULL_HOST
static const uint8_t *cart;
static size_t cart_bytes;
#endif

#ifdef N1_LIVE_ROUTES
#include "n1_live_host.c"
#endif

#ifdef N1_FULL_HOST
static unsigned read_index, row_index, visit_index, rank;
static struct cursor expert;
static struct jg_cart expert_cart[MAX_REQUESTS];
static struct jg_ram expert_ram[MAX_REQUESTS];
static unsigned pair_user;
static uint8_t operands[2][EXPERT_BYTES];
static unsigned copied[2];
static uint8_t *target;
static unsigned target_bytes;

static int before_pair(const struct object *obj)
{
    return obj->consumer==pair_user ? JG_DONE : JG_PAUSE;
}

static void consume_pair(const struct object *obj, const struct fragment *frag,
                         const unsigned char *data)
{
    unsigned member=(unsigned)(obj-expert.v->objects)-rank;
    assert(member<2 && obj->size==EXPERT_BYTES);
    assert(frag->offset==copied[member] && frag->size<=EXPERT_BYTES-copied[member]);
    memcpy(operands[member]+frag->offset,data,frag->size);
    copied[member]+=frag->size;
}

static void consume_read(const struct object *obj, const struct fragment *frag,
                         const unsigned char *data)
{
    assert(obj->size==target_bytes);
    assert(frag->offset<=target_bytes && frag->size<=target_bytes-frag->offset);
    memcpy(target+frag->offset,data,frag->size);
}

static void read_bound(void *dst, uint32_t source, uint32_t bytes)
{
    assert(read_index<sizeof(reads)/sizeof(*reads));
    const struct read_call *read=reads+read_index++;
    assert(read->position==position && read->site==live_site);
    assert(read->source==source && read->bytes==bytes);
    if (read->dense) {
        struct cursor c;
        struct jg_cart backing[MAX_REQUESTS];
        struct jg_ram landing[MAX_REQUESTS];
        begin_visit(&c,read->dense,EXPERT_VISITS+read_index-1,0,backing,landing);
        target=dst;
        target_bytes=bytes;
        c.consume=consume_read;
        assert(jg_run(&c.jg,c.v->rows,c.v->length,step,&c)==JG_DONE);
        finish_visit(&c);
        return;
    }

    assert(bytes==EXPERT_BYTES && live_site>=0 && live_site<N1_SITES);
    unsigned index=position*N1_SITES+(unsigned)live_site;
    if (!rank) {
        assert(index==visit_index);
        const struct visit *v=token_visits[position]+live_site;
        begin_visit(&expert,v,index,0,expert_cart,expert_ram);
        expert.before=before_pair;
        expert.consume=consume_pair;
    }
    assert(index==visit_index && rank<expert.v->objects_count);
    if (!(rank%2)) {
        unsigned r=0;
        while (r<expert.v->requests && expert.v->fragments[r].object<rank) ++r;
        assert(r<expert.v->requests && expert.v->fragments[r].source==source);
        pair_user=expert.v->objects[rank].consumer;
        copied[0]=copied[1]=0;
        int rc=jg_run(&expert.jg,expert.v->rows,expert.v->length,step,&expert);
        assert(rc==(rank+2==expert.v->objects_count ? JG_DONE : JG_PAUSE));
        assert(copied[0]==bytes && copied[1]==bytes);
    } else {
        unsigned r=0;
        while (r<expert.v->requests && expert.v->fragments[r].object<rank) ++r;
        assert(r<expert.v->requests && expert.v->fragments[r].source==source);
    }
    memcpy(dst,operands[rank%2],bytes);
    ++rank;
}
#endif

static void traced(const char *name, uint32_t crc)
{
#ifdef N1_FULL_HOST
    if (!strcmp(name,"out") && live_site>=0 && live_site<N1_SITES) {
        assert(rank==expert.v->objects_count);
        finish_visit(&expert);
        ++visit_index;
        rank=0;
    }
#endif
#ifdef N1_LIVE_ROUTES
    if (!strcmp(name,"out") && live_site>=0 && live_site<N1_SITES)
        live_visit_end();
#endif
    printf("X,%u,%d,%s,%08" PRIx32 "\n",position,live_site,name,crc);
}

static void n1_read(void *dst, uint32_t source, uint32_t bytes)
{
#ifdef N1_FULL_HOST
    read_bound(dst,source,bytes);
#elif defined(N1_LIVE_ROUTES)
    live_cart(dst,source,bytes);
#else
    assert(source<=cart_bytes && bytes<=cart_bytes-source);
    memcpy(dst,cart+source,bytes);
#endif
    printf("C,%u,%d,%u,%u\n",position,live_site,source,bytes);
}

#ifdef N1_FULL_HOST
struct indexed_read {
    const struct row_call *call;
    uint8_t *dst;
    uint8_t sector[512];
    unsigned index;
};

static int indexed_step(void *opaque, const struct jg_action *action)
{
    struct indexed_read *io=opaque;
    const struct row_call *r=io->call;
    size_t file_offset=(size_t)r->lba*512;
    /* This host window maps the single planned cart sector into local backing. */
    uint8_t *stage=io->sector+(r->stage-ROW_CART_BASE);
    switch (action->opcode) {
    case JG_SD_ISSUE:
        printf("SD,%u,%u,%zu,%u,%u\n",io->index,r->lba,file_offset,r->sectors,r->stage);
        return JG_DONE;
    case JG_SD_READY:
        memcpy(stage,rows+file_offset,sizeof(io->sector));
        return JG_DONE;
    case JG_PI_ISSUE:
        memcpy(arena+r->ram,stage+r->pi_offset,r->pi_bytes);
        printf("ROW_PI,%u,%u,%u,%u\n",io->index,r->stage+r->pi_offset,r->ram,r->pi_bytes);
        return JG_DONE;
    case JG_PI_JOIN_RESTORE:
        return JG_DONE;
    case JG_USE:
        memcpy(io->dst,arena+r->ram,r->valid);
        printf("ROW_USE,%u,%zu,%u\n",io->index,file_offset+r->pi_offset,r->valid);
        return JG_DONE;
    case JG_RELEASE:
        printf("ROW_RELEASE,%u,%u,%u\n",io->index,r->ram,r->pi_bytes);
        return JG_DONE;
    default:
        return JG_BAD;
    }
}

static void read_row_bound(uint8_t *dst, uint32_t row, uint64_t source)
{
    assert(row_index<ROW_COUNT);
    const struct row_call *r=row_calls+row_index;
    assert(r->position==position && r->row==row);
    const uint64_t file_offset=(uint64_t)r->lba*512;
    assert(r->sectors==1 && file_offset<=rows_bytes && 512<=rows_bytes-file_offset);
    assert(r->stage==ROW_CART_BASE && r->pi_offset%2==0);
    assert(r->pi_offset<=512 && r->pi_bytes<=512-r->pi_offset);
    assert(r->valid==N1_ROW_BYTES && r->pi_bytes==(N1_ROW_BYTES+7u)/8u*8u);
    assert(file_offset+r->pi_offset==source);
    assert(r->ram%8==0 && r->ram<=ARENA_BYTES && r->pi_bytes<=ARENA_BYTES-r->ram);

    struct indexed_read io={.call=r,.dst=dst,.index=row_index};
    struct jg_cursor cursor;
    struct jg_cart staging={0};
    struct jg_ram landing;
    jg_init(&cursor,1,&staging,1,&landing,1);
    const int result=jg_run(&cursor,r->actions,r->count,indexed_step,&io);
    if (result!=JG_DONE) {
        fprintf(stderr,"indexed row %u action %zu failed (%d)\n",row_index,cursor.next,result);
        abort();
    }
    assert(staging.released && !staging.retained);
    ++row_index;
}
#endif

static void n1_row(uint8_t *dst, uint32_t row)
{
    uint64_t source=n1_row_at(row);
    assert(source<=rows_bytes && N1_ROW_BYTES<=rows_bytes-source);
#ifdef N1_FULL_HOST
    read_row_bound(dst,row,source);
#elif defined(N1_LIVE_ROUTES)
    live_row(dst,row,source);
#else
    memcpy(dst,rows+source,N1_ROW_BYTES);
#endif
    printf("R,%u,%u,%" PRIu64 ",%u\n",position,row,source,N1_ROW_BYTES);
}

static const uint8_t *image(const char *dir, const char *name, size_t *bytes)
{
    char path[4096];
    int len=snprintf(path,sizeof(path),"%s/%s",dir,name);
    assert(len>0 && (size_t)len<sizeof(path));
    int fd=open(path,O_RDONLY);
    struct stat st;
    assert(fd>=0 && fstat(fd,&st)==0 && st.st_size>0);
    *bytes=(size_t)st.st_size;
    const uint8_t *p=mmap(NULL,*bytes,PROT_READ,MAP_PRIVATE,fd,0);
    assert(p!=MAP_FAILED);
    close(fd);
    return p;
}

int main(int argc, char **argv)
{
    assert(argc>=3 && argc<=N1_WIN+2);
    size_t resident_bytes, input_cart_bytes;
#ifdef N1_LIVE_ROUTES
    live_memory_init();
    uint8_t *const resident=live_arena+LIVE_resident;
    n1_state *const state=(n1_state *)(live_arena+LIVE_state);
    n1_kvb *const kv=(n1_kvb *)(live_arena+LIVE_kv);
    float *const logits=(float *)(live_arena+LIVE_logits);
    n1_buf=live_arena+LIVE_weights;
    n1_m=live_arena+LIVE_activation;
#else
    uint8_t resident[N1_RESIDENT_BYTES] N1_A16;
    static n1_state state_storage;
    n1_state *const state=&state_storage;
    static n1_kvb kv[N1_WIN/16*N1_KVN];
    static float logits[2048] N1_A16;
    n1_buf=malloc(700000);
    assert(n1_buf);
#endif
    const uint8_t *res=image(argv[1],"resident.bin",&resident_bytes);
    assert(resident_bytes==N1_RESIDENT_BYTES);
    memcpy(resident,res,resident_bytes);
    munmap((void *)res,resident_bytes);
    n1_res=resident;
    cart=image(argv[1],"cart.bin",&input_cart_bytes);
    rows=image(argv[1],"engram_rows.bin",&rows_bytes);
#ifdef N1_FULL_HOST
    assert(input_cart_bytes==CART_BYTES && rows_bytes==ROW_FILE_BYTES);
    assert((unsigned)(argc-2)==TOKEN_COUNT);
    arena=malloc(ARENA_BYTES);
    assert(arena);
    memset(arena,0xc7,ARENA_BYTES);
#else
    cart_bytes=input_cart_bytes;
#endif
#ifdef N1_LIVE_ROUTES
    live_require(cart_bytes==LIVE_CART_BYTES && rows_bytes==LIVE_ROW_FILE_BYTES,
                 "wrong image extent");
#endif
    n1_kv_init(state->kv,N1_KVN,kv);
    for (position=0;position<(unsigned)(argc-2);++position) {
        char *end;
        long id=strtol(argv[position+2],&end,10);
        assert(!*end && id>=0 && id<2048);
#ifdef N1_FULL_HOST
        assert(id==tokens[position]);
#endif
#ifdef N1_LIVE_ROUTES
        live_next_site=0;
#endif
        live_site=99;
        int next=n1_step(state,(int)id,logits);
        assert(!n1_err);
#ifdef N1_LIVE_ROUTES
        live_require(live_next_site==N1_SITES && live_rank==N1_TOPK,"unfinished route visits");
        live_memory_check();
#endif
        printf("T,%u,%d,%08" PRIx32 "\n",position,next,n1_crcf(logits,2048));
        printf("Y,%u",position);
        for (unsigned i=0;i<2048;++i) {
            uint32_t bits;
            memcpy(&bits,logits+i,sizeof(bits));
            printf(",%08" PRIx32,bits);
        }
        puts("");
#ifdef N1_FULL_HOST
        assert(!rank && visit_index==(position+1)*N1_SITES);
        for (unsigned i=0;i<MR_COUNT;++i) assert(!owners[i]);
#endif
    }
#ifdef N1_FULL_HOST
    assert(read_index==sizeof(reads)/sizeof(*reads) && row_index==ROW_COUNT);
    free(arena);
#endif
#ifdef N1_LIVE_ROUTES
    printf("LIVE_WEIGHT_HIGH,%u\n",live_weight_high);
    free(live_arena);
#else
    free(n1_buf);
#endif
    munmap((void *)cart,input_cart_bytes);
    munmap((void *)rows,rows_bytes);
}
