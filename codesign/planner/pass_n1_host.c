/* Host-only binding of acknowledged catalog data and retained RDRAM to jg_run. */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

/* PASS_TABLES */

struct cursor {
    const struct visit *v;
    unsigned index, fault;
    struct jg_cursor jg;
    unsigned calls;
    /* Optional live consumer binding. A rejected action can pause at the
     * next pair boundary before any ownership or byte movement. */
    int (*before)(const struct object *);
    void (*consume)(const struct object *, const struct fragment *, const unsigned char *);
    bool used[MAX_REQUESTS], released[MAX_REQUESTS];
};

static const unsigned char *cart;
static unsigned char *arena;
static const char *owners[MRP_STORAGE];

static void check_guard(unsigned slot)
{
    unsigned lo, hi;
    assert(mrp_guard_span(slot,&lo,&hi));
    for (unsigned p=lo;p<mr_base[slot];++p) assert(arena[p]==0xc7);
    for (unsigned p=mr_base[slot]+mr_size[slot];p<hi;++p) assert(arena[p]==0xc7);
}

static unsigned address(const struct object *o,const struct fragment *f)
{
    unsigned dest;
    if (o->slot < MR_COUNT) {
        check_guard(o->slot);
        assert(mrp_source(o->slot,f->offset,f->size,&dest));
        assert(dest==o->base+f->offset);
    } else {
        assert(f->offset<=o->size && f->size<=o->size-f->offset);
        dest=o->base+f->offset;
    }
    assert(dest<=ARENA_BYTES && f->size<=ARENA_BYTES-dest);
    return dest;
}

static int step(void *opaque, const struct jg_action *a)
{
    struct cursor *s=opaque;
    const struct visit *v=s->v;
    const struct fragment *f=v->fragments+a->request;
    const struct object *o=v->objects+f->object;
    if (s->before) {
        int rc=s->before(o);
        if (rc) return rc;
    }
    unsigned dest=address(o,f);
    ++s->calls;
    if (a->opcode==JG_PI_ISSUE) {
        assert(!o->hit);
        for (unsigned i=0;i<v->requests;++i) {
            if (s->jg.ram[i].state==JG_EMPTY) continue;
            unsigned req=s->jg.ram[i].request;
            const struct fragment *other=v->fragments+req;
            unsigned base=address(v->objects+other->object,other);
            assert(dest+f->size<=base || base+other->size<=dest);
        }
        memcpy(arena+dest,cart+f->source,f->size);
        if (!s->fault)
            printf("PI,%u,%u,%u,%u,%u\n",s->index,a->request,f->source,dest,f->size);
    } else if (a->opcode==JG_PI_JOIN_RESTORE) {
        if (s->fault==1) return JG_FAULT;
    } else if (a->opcode==JG_USE || a->opcode==JG_RELEASE) {
        for (unsigned i=0;i<v->requests;++i) {
            if (v->objects[v->fragments[i].object].consumer!=o->consumer) continue;
            if (a->opcode==JG_USE)
                assert(s->jg.ram[i].state==JG_READY || s->jg.ram[i].state==JG_USED);
            else
                assert(s->used[i]);
        }
        assert(!memcmp(arena+dest,cart+f->source,f->size));
        if (a->opcode==JG_USE) {
            assert(!s->used[a->request]);
            s->used[a->request]=true;
            if (s->consume) s->consume(o,f,arena+dest);
            if (!s->fault)
                printf("USE,%u,%u,%u,%s,%u,%u,%u\n",s->index,a->request,o->consumer,
                       o->identity,f->source,f->size,o->hit);
        } else {
            if (s->fault==2) return JG_FAULT;
            assert(!s->released[a->request]);
            s->released[a->request]=true;
        }
    } else {
        assert(false); /* Catalog residency supplies PI only. */
    }
    return JG_DONE;
}

static void begin_visit(struct cursor *s, const struct visit *v, unsigned index,
                        unsigned fault, struct jg_cart *c, struct jg_ram *r)
{
    *s=(struct cursor){.v=v,.index=index,.fault=fault};
    assert(v->requests<=MAX_REQUESTS);
    unsigned first,count;
    assert(mrp_slice(v->layer,&first,&count));
    for (unsigned i=0;i<v->requests;++i)
        c[i]=(struct jg_cart){.catalog=true};
    jg_init(&s->jg,v->requests,c,v->requests,r,v->requests);
    bool claimed[MRP_STORAGE]={false};
    for (unsigned i=0;i<v->objects_count;++i) {
        const struct object *o=v->objects+i;
        if (o->slot>=MR_COUNT) continue;
        assert(first<=o->slot && o->slot<first+count && !claimed[o->slot]);
        claimed[o->slot]=true;
        assert(o->hit==(owners[o->slot]!=NULL));
        if (o->hit) assert(!strcmp(owners[o->slot],o->identity));
    }
    for (unsigned i=0;i<v->requests;++i) {
        const struct fragment *f=v->fragments+i;
        const struct object *o=v->objects+f->object;
        if (o->hit) {
            assert(o->slot<MR_COUNT);
            assert(!memcmp(arena+address(o,f),cart+f->source,f->size));
            r[i]=(struct jg_ram){.request=i,.state=JG_READY,.cart=i};
        }
    }
}

static void finish_visit(const struct cursor *s)
{
    const struct visit *v=s->v;
    unsigned first,count;
    assert(mrp_slice(v->layer,&first,&count));
    /* Publish new ownership once, only after the final consumer and joins. */
    for (unsigned i=0;i<v->requests;++i)
        assert(s->released[i]);
    for (unsigned i=0;i<v->objects_count;++i) {
        const struct object *o=v->objects+i;
        if (o->slot<MR_COUNT && !o->hit) {
            assert(!owners[o->slot]);
            check_guard(o->slot);
            owners[o->slot]=o->identity;
        }
    }
    for (unsigned i=0;i<v->returns;++i) {
        unsigned slot=v->handback[i];
        assert(first<=slot && slot<first+count && owners[slot]);
        check_guard(slot);
        owners[slot]=NULL;
        printf("HANDBACK,%u,%u\n",s->index,slot);
    }
}

#ifndef N1_FULL_HOST
static int visit(unsigned index,unsigned fault)
{
    const struct visit *v=visits+index;
    struct jg_cart c[MAX_REQUESTS];
    struct jg_ram r[MAX_REQUESTS];
    struct cursor s;
    begin_visit(&s,v,index,fault,c,r);
    int rc=jg_run(&s.jg,v->rows,v->length,step,&s);
    if (fault) {
        unsigned calls=s.calls;
        assert(rc==JG_FAULT && s.jg.pi==(fault==1));
        assert(jg_run(&s.jg,v->rows,v->length,step,&s)==JG_FAULT && s.calls==calls);
        unsigned live=0;
        for (unsigned i=0;i<MR_COUNT;++i) live+=owners[i]!=NULL;
        assert(live);
        printf("RETAIN,%u,%u,%u\n",index,fault,live);
        return rc;
    }
    assert(rc==JG_DONE);
    finish_visit(&s);
    return rc;
}

int main(int argc,char **argv)
{
    assert(argc==3);
    unsigned fault=(unsigned)atoi(argv[2]);
    int fd=open(argv[1],O_RDONLY);
    assert(fd>=0);
    cart=mmap(NULL,CART_BYTES,PROT_READ,MAP_PRIVATE,fd,0);
    assert(cart!=MAP_FAILED);
    arena=malloc(ARENA_BYTES);
    assert(arena);
    memset(arena,0xc7,ARENA_BYTES);
    for (unsigned i=0;i<VISIT_COUNT;++i) {
        if (fault && i==1) {
            assert(visit(i,fault)==JG_FAULT);
            break;
        }
        assert(visit(i,0)==JG_DONE);
    }
    if (!fault) {
        for (unsigned i=0;i<MR_COUNT;++i) assert(!owners[i]);
        puts("DONE");
    }
    munmap((void *)cart,CART_BYTES);
    close(fd);
    free(arena);
}
#endif
