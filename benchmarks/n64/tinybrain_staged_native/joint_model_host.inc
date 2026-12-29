/* Model descriptors resolve common action ordinals to the admitted fragments. */
struct model_fragment {
    const char *id;
    uint32_t source, address, bytes, offset;
    uint16_t load;
    uint8_t cart, ram;
};
struct model_range { uint32_t lo, hi; };
struct model_user {
    const char *id;
    const uint16_t *inputs;
    size_t count;
};
struct model_case {
    const char *name;
    const struct jg_action *actions;
    size_t actions_count;
    const struct model_fragment *fragments;
    const struct model_user *users;
    size_t users_count;
    const struct model_range *cart, *ram;
    uint16_t requests;
    uint8_t carts, rams;
};

struct model_host {
    const struct model_case *plan;
    bool *held, *joined, *used;
    size_t next_user;
    unsigned pending, issues, joins, releases, crossed;
    uint32_t digest;
    uint64_t bytes;
    bool pwd0, fail_join, fail_consumer, trace;
};

static bool within(struct model_range r,uint32_t start,uint32_t bytes)
{
    return r.lo<=start && start<r.hi && bytes<=r.hi-start;
}

static void observe_users(struct model_host *host)
{
    const struct model_case *p=host->plan;
    while (host->next_user<p->users_count) {
        const struct model_user *user=p->users+host->next_user;
        for (size_t i=0;i<user->count;i++) {
            unsigned input=user->inputs[i];
            if (!host->used[input]) return;
            assert(host->joined[input] && host->held[input]);
        }
        ++host->next_user;
        host->crossed+=host->pwd0;
        if (host->trace) printf("USER,%s,%s,pending=%u\n",p->name,user->id,host->pwd0);
        for (size_t i=0;i<user->count;i++) {
            const struct model_fragment *f=p->fragments+user->inputs[i];
            host->digest=(host->digest^f->source)*16777619u;
            host->digest=(host->digest^f->bytes)*16777619u;
        }
    }
}

static int model_step(void *ctx,const struct jg_action *a)
{
    struct model_host *h=ctx;
    const struct model_case *p=h->plan;
    const unsigned i=a->request;
    const struct model_fragment *f=p->fragments+i;
    assert(a->cart==f->cart && a->ram==f->ram);
    switch (a->opcode) {
    case JG_PI_ISSUE:
        assert(!h->pwd0 && !h->held[i] && !h->joined[i]);
        assert(within(p->cart[a->cart],f->source,f->bytes));
        assert(within(p->ram[a->ram],f->address,f->bytes));
        for (unsigned j=0;j<p->requests;j++) {
            if (!h->held[j]) continue;
            const struct model_fragment *previous=p->fragments+j;
            assert(f->address+f->bytes<=previous->address ||
                   previous->address+previous->bytes<=f->address);
        }
        h->pending=i;
        h->held[i]=h->pwd0=true;
        ++h->issues;
        h->bytes+=f->bytes;
        if (h->trace)
            printf("PI,%s,%u,%s,%u,%u,%08x,%08x,%u\n",p->name,i,f->id,f->load,f->offset,
                   f->source,f->address,f->bytes);
        return JG_DONE;
    case JG_PI_JOIN_RESTORE:
        assert(h->pwd0 && h->pending==i && h->held[i]);
        if (h->fail_join && h->issues>1) return JG_FAULT;
        h->joined[i]=true;
        h->pwd0=false;
        ++h->joins;
        if (h->trace) printf("JOIN_RESTORE,%s,%u\n",p->name,i);
        return JG_DONE;
    case JG_USE:
        assert(h->joined[i] && h->held[i] && !h->used[i]);
        for (unsigned j=0;j<p->requests;j++)
            if (p->fragments[j].load==f->load) assert(h->joined[j] && h->held[j]);
        if (h->fail_consumer && h->pwd0) return JG_FAULT;
        h->used[i]=true;
        observe_users(h);
        return JG_DONE;
    case JG_RELEASE:
        assert(h->held[i] && h->joined[i] && h->used[i]);
        for (size_t u=h->next_user;u<p->users_count;u++)
            for (size_t j=0;j<p->users[u].count;j++)
                assert(p->users[u].inputs[j]!=i);
        h->held[i]=false;
        ++h->releases;
        if (h->trace) printf("RELEASE,%s,%u\n",p->name,i);
        return JG_DONE;
    default:
        /* This catalog came from acknowledged resident Flow operands. */
        return JG_BAD;
    }
}

static void model_run(const struct model_case *p,int fault)
{
    struct jg_cursor cursor;
    struct jg_cart cart[p->carts];
    struct jg_ram ram[p->rams];
    bool held[p->requests], joined[p->requests], used[p->requests];
    for (unsigned i=0;i<p->carts;i++) cart[i]=(struct jg_cart){.catalog=true};
    for (unsigned i=0;i<p->requests;i++) held[i]=joined[i]=used[i]=false;
    struct model_host h={.plan=p,.held=held,.joined=joined,.used=used,
                         .trace=!fault,.fail_join=fault==1,.fail_consumer=fault==2};
    jg_init(&cursor,p->requests,cart,p->carts,ram,p->rams);
    int rc=jg_run(&cursor,p->actions,p->actions_count,model_step,&h);
    if (fault) {
        assert(rc==JG_FAULT && cursor.pi && h.pwd0 && h.held[h.pending]);
        const struct jg_action *a=p->actions+cursor.next;
        assert(held[a->request]);
        if (fault==1) assert(held[0] && joined[0] && h.pending!=0);
        if (fault==2) assert(h.pending!=a->request && joined[a->request]);
        unsigned issues=h.issues, releases=h.releases;
        assert(jg_run(&cursor,p->actions,p->actions_count,model_step,&h)==JG_FAULT);
        assert(h.issues==issues && h.releases==releases && h.pwd0 && h.held[h.pending]);
        printf("RETAIN,%s,fault=%d,pending=%u,current=%u\n",p->name,fault,h.pending,a->request);
        return;
    }
    assert(rc==JG_DONE && !h.pwd0 && !cursor.pi && !cursor.sd && h.next_user==p->users_count);
    assert(h.issues==p->requests && h.joins==h.issues && h.releases==h.issues);
    for (unsigned i=0;i<p->requests;i++) assert(!held[i]);
    for (unsigned i=0;i<p->carts;i++) assert(cart[i].catalog);
    printf("HANDBACK,%s,%u,%llu,%zu,%08x,%u\n",p->name,h.issues,
           (unsigned long long)h.bytes,h.next_user,h.digest,h.crossed);
}
/* Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79 */
