
/* Geometry comes from Sim's checked fixture. Only the transport is mocked. */
struct witness {
    unsigned sd,pi,valid,rows,kept,evicted,storage;
    bool pi_owned, sp_joined, pending_fault;
};

static int observe(void *ctx,const struct jg_action *a)
{
    struct witness *w=ctx;
    const unsigned *d=jg_tail_desc[a->request];
    switch (a->opcode) {
    case JG_SD_ISSUE:
        assert(!w->pi_owned);
        w->sd+=d[1];
        w->storage=d[0];
        printf("tail SD %u %u\n",d[0],d[1]);
        break;
    case JG_PI_ISSUE:
        assert(w->storage==d[0] && !w->pi_owned && w->sp_joined);
        w->pi+=d[1];
        w->pi_owned=true;
        break;
    case JG_PI_JOIN_RESTORE:
        assert(w->pi_owned);
        w->pi_owned=false;
        break;
    case JG_USE:
        assert(!w->pi_owned && w->sp_joined);
        if (w->pending_fault) return JG_FAULT;
        w->valid+=d[2];
        w->rows+=d[3];
        w->sp_joined=false;
        break;
    case JG_RELEASE:
        assert(!w->sp_joined);
        /* Acknowledge the modeled last consumer, DMA and fold. */
        w->sp_joined=true;
        break;
    case JG_KEEP: ++w->kept; break;
    case JG_EVICT: ++w->evicted; break;
    }
    return JG_DONE;
}

#define COUNT(a) (sizeof(a)/sizeof((a)[0]))

int main(void)
{
    struct jg_cursor cursor;
    struct jg_ram ram[1];
    struct jg_cart cart[1]={{0}};
    struct witness w={.sp_joined=true};
    jg_init(&cursor,2,cart,1,ram,1);
    assert(!jg_run(&cursor,jg_tail,COUNT(jg_tail),observe,&w));
    assert(w.sd==1024 && w.pi==1024 && w.valid==672 && w.rows==48 && w.sp_joined);
    printf("tail SD/PI %u/%u, valid %u, rows %u\n",w.sd,w.pi,w.valid,w.rows);

    *cart=(struct jg_cart){0};
    w=(struct witness){.sp_joined=true};
    jg_init(&cursor,1,cart,1,ram,1);
    assert(!jg_run(&cursor,jg_keep,COUNT(jg_keep),observe,&w));
    assert(cart[0].retained && w.kept==1);
    jg_init(&cursor,1,cart,1,ram,1);
    assert(!jg_run(&cursor,jg_hit,COUNT(jg_hit),observe,&w));
    assert(cart[0].retained && w.sd==512 && w.pi==1024);
    cart[0].request=JG_NONE; /* Inbound version is distinct from this admitted request. */
    jg_init(&cursor,1,cart,1,ram,1);
    assert(!jg_run(&cursor,jg_replace,COUNT(jg_replace),observe,&w));
    assert(cart[0].retained && w.kept==2 && w.evicted==1 && w.sd==1024);
    puts("carry published after release, reused without SD, evicted before replacement");

    *cart=(struct jg_cart){.catalog=true};
    w=(struct witness){.sp_joined=true,.storage=jg_tail_desc[0][0]};
    const struct jg_action conflict[]={
        {0,JG_PI_ISSUE,0,0,0}, {0,JG_PI_JOIN_RESTORE,0,0,0}, {1,JG_PI_ISSUE,0,0,0}
    };
    jg_init(&cursor,2,cart,1,ram,1);
    assert(jg_run(&cursor,conflict,COUNT(conflict),observe,&w)==JG_BAD);
    assert(cursor.next==2 && ram[0].state==JG_READY && w.pi==512);

    *cart=(struct jg_cart){0};
    w=(struct witness){.sp_joined=true,.pending_fault=true};
    jg_init(&cursor,2,cart,1,ram,1);
    assert(jg_run(&cursor,jg_tail,COUNT(jg_tail),observe,&w)==JG_FAULT);
    size_t failed=cursor.next;
    assert(jg_run(&cursor,jg_tail,COUNT(jg_tail),observe,&w)==JG_FAULT);
    assert(cursor.next==failed && cursor.sd && ram[0].state==JG_READY);
    puts("storage conflict rejected; failed consumer stopped with original leases");
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
