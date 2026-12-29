#ifdef Q8_FULL
struct q8_window {
    uint32_t source;
    unsigned bytes, retained, count;
    const struct q8_request *requests;
    const unsigned *cart_offsets;
    const struct jg_action *actions[2];
    size_t lengths[2];
};
/* Q8_WINDOWS */
static unsigned q8_next, q8_probe;
static float q8_control[2][Q8_ROWS];
static uint8_t q8_check[Q8_HOME];

static int q8_direct(uint32_t offset,void *dst,size_t size)
{
    return fseek(q8_model,offset,SEEK_SET) || fread(dst,1,size,q8_model)!=size ? -1 : 0;
}

static int q8_run_window(struct q8_read *read,const struct q8_window *w,unsigned rams)
{
    for (unsigned i=0;i<w->count;++i) {
        read->fragments[i]=w->requests[i];
        read->cart_offset[i]=w->cart_offsets[i];
        struct jg_action sd={i,JG_SD_ISSUE,i,0,0};
        if (q8_cb(read,&sd)!=JG_DONE) return JG_FAULT;
        sd.opcode=JG_SD_READY;
        if (q8_cb(read,&sd)!=JG_DONE) return JG_FAULT;
        read->cart[i].catalog=true;
    }
    jg_init(&read->cursor,w->count,read->cart,w->count,read->ram,rams);
    return jg_run(&read->cursor,w->actions[rams-1],w->lengths[rams-1],q8_cb,read);
}

/* Each native call ends before project_as consumes and retains its edge sector.
 * No earlier native read can write the CPU staging buffer for a later band. */
static int q8_full_read(uint32_t offset,void *dst,size_t size)
{
    const struct q8_window *w=q8_windows+q8_next;
    if (offset!=w->source || size!=w->bytes) {
        if (q8_next || offset==q8_windows[0].source) return -1;
        return 1;
    }
    if (dst!=buffer+w->retained) return -1;
    if (w->retained) {
        assert(!q8_direct(offset-w->retained,q8_check,w->retained));
        assert(!memcmp(buffer,q8_check,w->retained));
        printf("EDGE,%u,%u,%u,%u\n",q8_probe,q8_next,offset-w->retained,w->retained);
    }
    struct q8_read read={.out=dst,.traced=true,.visit=q8_next,.probe=q8_probe};
    if (q8_run_window(&read,w,q8_rams)!=JG_DONE || read.held || read.pwd0 ||
        read.out!=(unsigned char *)dst+size) return -1;
    /* Check every assembled sector against the original file before compute. */
    for (size_t done=0;done<size;) {
        size_t bytes=size-done<sizeof q8_check ? size-done : sizeof q8_check;
        assert(!q8_direct(offset+done,q8_check,bytes));
        assert(!memcmp((unsigned char *)dst+done,q8_check,bytes));
        done+=bytes;
    }
    if (++q8_next==Q8_LENGTH(q8_windows)) {
        q8_next=0;
        ++q8_bound;
    }
    return 0;
}

static void q8_projection(float output[2][Q8_ROWS])
{
    float inputs[2][Q8_COLS];
    for (unsigned j=0;j<Q8_COLS;++j) {
        inputs[0][j]=((int)(j%37)-18)*0x1p-5f;
        inputs[1][j]=((int)(j%53)-26)*0x1p-6f;
    }
    assert(layers[0].q==Q8_Q_FIRST);
    const struct matvec jobs[]={{inputs[0],output[0]},{inputs[1],output[1]}};
    assert(!project_as(layers[0].q,Q8_COLS,Q8_ROWS,jobs,2,BODY_TYPE));
}

static void q8_reference(void)
{
    assert(!tb_init(q8_direct));
    q8_projection(q8_control);
}

static void q8_compare_projection(void)
{
    float output[2][Q8_ROWS];
    unsigned sd_before=q8_sd, pi_before=q8_pi;
    q8_probe=1;
    q8_projection(output);
    assert(q8_next==0 && q8_bound==1);
    assert(!memcmp(output,q8_control,sizeof output));
    uint32_t digest=2166136261u;
    for (unsigned i=0;i<2;++i)
        for (unsigned j=0;j<Q8_ROWS;++j) {
            uint32_t bits;
            memcpy(&bits,&output[i][j],sizeof bits);
            digest=(digest^bits)*16777619u;
        }
    printf("PROJECTION,%u,%u,%08" PRIx32 "\n",2u,Q8_ROWS,digest);
    q8_probe=q8_bound=0;
    q8_sd=sd_before;
    q8_pi=pi_before;
}

static void q8_projection_fault(void)
{
    static unsigned char failed[sizeof buffer];
    struct q8_read read={.out=failed,.fault=true};
    assert(q8_run_window(&read,q8_windows,2)==JG_FAULT);
    assert(read.held && read.pwd0 && read.cursor.pi && !read.cursor.used && read.out==failed);
    assert(read.cart[0].catalog && !read.cart[0].released);
    assert(read.ram[read.held-1].state==JG_BUSY);
    size_t next=read.cursor.next;
    assert(jg_run(&read.cursor,q8_windows[0].actions[1],q8_windows[0].lengths[1],
                  q8_cb,&read)==JG_FAULT && read.cursor.next==next);
    puts("FAULT,projection retained cart,PI,landing");
}
#endif
