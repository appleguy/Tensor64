/* Original V6 host-only SD/cart/PI adapter. Physical grants are absent. */
#include <assert.h>
#include <inttypes.h>
#include <stdlib.h>

enum { Q8_SECTOR=512, Q8_HOME=65536 };
/* Q8_BINDING */
#ifndef Q8_REQUESTS
#define Q8_REQUESTS 2u
#define Q8_CART_BYTES (2*Q8_HOME)
#endif
static FILE *q8_model;
static _Alignas(64) unsigned char q8_cart[Q8_CART_BYTES], q8_ram[2][Q8_HOME];
static unsigned q8_routes, q8_bound;
static uint32_t q8_digest, q8_sd, q8_pi;

static void q8_route(int pos,int layer,const int *ids,const float *prob)
{
    (void)prob;
    printf("ROUTE,%d,%d,%d,%d,%d,%d\n",pos,layer,ids[0],ids[1],ids[2],ids[3]);
    for (unsigned i=0;i<4;i++) q8_digest=(q8_digest^ids[i])*16777619u;
    ++q8_routes;
}
#define TB_ROUTE q8_route
/* Q8_NATIVE_DECODER */

struct q8_request { uint32_t file; size_t bytes, skip, padded; };
struct q8_read {
    struct jg_cursor cursor;
    struct jg_cart cart[Q8_REQUESTS];
    struct jg_ram ram[2];
    struct q8_request fragments[Q8_REQUESTS];
    unsigned char *out;
    unsigned held, cart_offset[Q8_REQUESTS], visit, probe;
    bool pwd0, fault, traced;
};

static struct q8_request q8_fragment(uint32_t offset,size_t bytes)
{
    size_t skip=offset%Q8_SECTOR;
    return (struct q8_request){offset-skip,bytes,skip,
        (skip+bytes+Q8_SECTOR-1)/Q8_SECTOR*Q8_SECTOR};
}

static int q8_cb(void *opaque,const struct jg_action *action)
{
    struct q8_read *read=opaque;
    struct q8_request *r=&read->fragments[action->request];
    if (read->cart_offset[action->cart]>Q8_CART_BYTES ||
        r->padded>Q8_CART_BYTES-read->cart_offset[action->cart] || r->padded>Q8_HOME)
        return JG_FAULT;
    unsigned char *cart=q8_cart+read->cart_offset[action->cart], *ram=q8_ram[action->ram];
#ifdef Q8_FULL
    if (read->traced && action->opcode>=JG_PI_ISSUE && action->opcode<=JG_RELEASE)
        printf("ACT,%u,%u,%u,%u,%u,%zu,%u,%u,%p,%u\n",read->probe,read->visit,
            action->opcode-JG_PI_ISSUE,action->request,r->file,r->padded,
            action->cart,action->ram,(void *)ram,read->held);
#endif
    switch (action->opcode) {
    case JG_SD_ISSUE:
        if (read->pwd0 || !r->padded || r->padded>Q8_HOME ||
            r->file>=TB_GGUF_BYTES) return JG_FAULT;
        ++q8_sd;
        size_t available=TB_GGUF_BYTES-r->file;
        if (available>r->padded) available=r->padded;
        if (fseek(q8_model,r->file,SEEK_SET) ||
            fread(cart,1,available,q8_model)!=available) return JG_FAULT;
        if (available<r->padded) memset(cart+available,0,r->padded-available);
        return JG_DONE;
    case JG_SD_READY:
        return read->pwd0 ? JG_FAULT : JG_DONE;
    case JG_PI_ISSUE:
        if (read->pwd0 || read->held) return JG_FAULT;
        ++q8_pi;
        read->pwd0=true;
        read->held=action->ram+1;
        memcpy(ram,cart,r->padded);
        if (read->traced)
            printf("PI,%u,%u,%zu,%zu,%u,%p\n",action->request,r->file/Q8_SECTOR,
                   r->padded/Q8_SECTOR,(size_t)Q8_Q_SKIP,action->ram,(void *)ram);
        return JG_DONE;
    case JG_PI_JOIN_RESTORE:
        if (read->fault || !read->pwd0 || read->held!=action->ram+1) return JG_FAULT;
        read->pwd0=false;
        read->held=0;
        return JG_DONE;
    case JG_USE:
        if (read->held==action->ram+1) return JG_FAULT;
        memcpy(read->out,ram+r->skip,r->bytes);
        read->out+=r->bytes;
        return JG_DONE;
    case JG_RELEASE:
        return read->held==action->ram+1 ? JG_FAULT : JG_DONE;
    default:
        return JG_BAD;
    }
}

#define Q8_LENGTH(a) (sizeof(a)/sizeof((a)[0]))
#ifndef Q8_SESSION
/* Routine file reads need one ordinary, joined transfer at a time. */
static const struct jg_action q8_single[]={
    {0,JG_SD_ISSUE,0,0,0}, {0,JG_SD_READY,0,0,0},
    {0,JG_PI_ISSUE,0,0,0}, {0,JG_PI_JOIN_RESTORE,0,0,0},
    {0,JG_USE,0,0,0}, {0,JG_RELEASE,0,0,0}
};
static const struct jg_action *q8_actions;
static size_t q8_action_count;
static unsigned q8_rams;
/* Q8_FULL_READER */

static int q8_read_at(uint32_t offset,void *dst,size_t size)
{
    if (offset>TB_GGUF_BYTES || size>TB_GGUF_BYTES-offset) return -1;
#ifdef Q8_FULL
    int full=q8_full_read(offset,dst,size);
    if (full<=0) return full;
#else
    const uint32_t start=Q8_Q_FIRST/Q8_SECTOR*Q8_SECTOR;
    const size_t pad=Q8_Q_PADDED;
    if (offset==start && size==2*pad-Q8_SECTOR) {
        struct q8_read read={.out=dst,.traced=true,.cart_offset={0,Q8_CART_SECOND},.fragments={
            {start,pad,0,pad}, {start+pad-Q8_SECTOR,pad-Q8_SECTOR,Q8_SECTOR,pad}}};
        /* The chosen stream starts from two independently acknowledged
         * resident packets. Charge both ordinary host SD stages here. */
        for (unsigned i=0;i<2;i++) {
            struct jg_action sd={i,JG_SD_ISSUE,i,0,0};
            if (q8_cb(&read,&sd)!=JG_DONE) return -1;
            sd.opcode=JG_SD_READY;
            if (q8_cb(&read,&sd)!=JG_DONE) return -1;
            read.cart[i].catalog=true;
        }
        jg_init(&read.cursor,2,read.cart,2,read.ram,q8_rams);
        if (jg_run(&read.cursor,q8_actions,q8_action_count,q8_cb,&read)!=JG_DONE ||
            read.held || read.pwd0 || read.out!=(unsigned char *)dst+size) return -1;
        ++q8_bound;
        return 0;
    }
#endif
    unsigned char *out=dst;
    while (size) {
        size_t bytes=Q8_HOME-offset%Q8_SECTOR;
        if (bytes>size) bytes=size;
        struct q8_read read={.out=out,.fragments={q8_fragment(offset,bytes)}};
        jg_init(&read.cursor,1,read.cart,1,read.ram,1);
        if (jg_run(&read.cursor,q8_single,Q8_LENGTH(q8_single),q8_cb,&read)!=JG_DONE ||
            read.held || read.pwd0) return -1;
        offset+=bytes;
        out+=bytes;
        size-=bytes;
    }
    return 0;
}

static void q8_arm(const struct jg_action *rows,size_t count,unsigned rams)
{
    q8_actions=rows;
    q8_action_count=count;
    q8_rams=rams;
    q8_routes=q8_bound=q8_sd=q8_pi=0;
    q8_digest=2166136261u;
    assert(!tb_init(q8_read_at));
#ifdef Q8_FULL
    q8_compare_projection();
#endif
    int output=tb_prompt_step(tb_prompt,TB_PROMPT_COUNT);
    if (output<0 || !q8_bound || q8_routes!=12*TB_PROMPT_COUNT) {
        fprintf(stderr,"V6 output=%d routes=%u bound=%u decoder=%s\n",
                output,q8_routes,q8_bound,tb_error());
        exit(1);
    }
    printf("DONE,%d,%u,%08" PRIx32 ",%u,%u,%u\n",output,q8_routes,q8_digest,q8_bound,q8_sd,q8_pi);
}

static void q8_failure(void)
{
    unsigned char out[16]={0};
    struct q8_read read={.out=out,.fault=true,
                        .fragments={q8_fragment(Q8_Q_FIRST,sizeof out)}};
    jg_init(&read.cursor,1,read.cart,1,read.ram,1);
    assert(jg_run(&read.cursor,q8_single,Q8_LENGTH(q8_single),q8_cb,&read)==JG_FAULT);
    assert(read.held==1 && read.pwd0 && read.cursor.pi &&
           read.ram[0].state==JG_BUSY && read.cart[0].state==JG_READY && !read.cart[0].released &&
           read.cursor.used==0 && read.out==out);
    puts("FAULT,retained cart,PI,landing");
}

#endif

/* Author · packed-lowering · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1 */
