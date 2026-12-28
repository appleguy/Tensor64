#include <assert.h>
#include <inttypes.h>
#include <stdlib.h>
/* LAYOUT */
/* MAP */

static bool mock_fast(bool available, bool direct, uintptr_t dst,
                      uint32_t lba, uint32_t count)
{
    return use_fast(available, direct, 0x80010000u + (dst & 15), lba, count);
}
#define use_fast mock_fast

enum { FAST_OK, FAST_PREFLIGHT, FAST_SD, FAST_PI, BASE=17 };
struct measure { uint64_t calls, sectors, sd, errors; };
struct stamps { unsigned unused; };
typedef struct stamps fast_stamps;
static struct measure transport[2], totals;
static bool fast_available=true, dual_available=true, fast_restored=true, restored=true;
static bool cleanup_blocked, profile_supported=true, profile_arming;
static bool cached, active, fail_sd, fail_pi, fail_timeout;
static uint32_t selected_lba, sd_cart, sd_n;
static uint64_t sd_B, pi_B, sd_calls, pi_calls, concurrent, clock_count;
static unsigned fast_error;
static struct tb_disk disk;
static bool ready=true;
static uint8_t *arena;
static unsigned live_scratch;
static uint64_t scratch_mask;

static uint64_t tick(void) { return ++clock_count; }

static uint8_t payload(uint32_t pos)
{
    const struct { unsigned start, end, block, scale; } t[] = {
        {Q_AT,Q_AT+D*432,144,0}, {K_AT,K_AT+KV*432,144,0},
        {V_AT,V_AT+KV*816,34,0}, {O_AT,O_AT+D*432,144,0},
        {H_AT,H_AT+TB_VOCAB*630,210,208}
    };
    if (pos >= ATTN_NORM_AT && pos < ATTN_NORM_AT+D*4)
        return (uint8_t)(0x3f800000u >> ((pos-ATTN_NORM_AT)%4)*8);
    for (size_t j=0; j<sizeof t/sizeof t[0]; ++j) {
        if (pos < t[j].start || pos >= t[j].end) continue;
        const unsigned x = pos - t[j].start, lane=x%t[j].block;
        if (lane==t[j].scale || (t[j].block==144 && lane==2))
            return (x/t[j].block)%11==0;
        if (lane==t[j].scale+1 || (t[j].block==144 && lane==3))
            return (x/t[j].block)%11==0 ? 0 : (0x20 | ((x/t[j].block & 1) << 7));
        return (uint8_t)((x*73u + (pos>>9)*61u) ^ (x>>7));
    }
    return (uint8_t)(pos ^ (pos>>9));
}

static void fill(void *dst, uint32_t lba, uint32_t count)
{
    for (unsigned i=0; i<count*512; ++i)
        ((uint8_t *)dst)[i] = payload((lba-BASE)*512+i);
}

static uint8_t *cart_bytes(uint32_t cart, unsigned n)
{
    assert(cart >= 0x10800000 && cart <= 0x13800000 &&
           n <= 0x13800000u-cart && (cart&0x1ffffu)+n <= 0x20000);
    return arena + cart-0x10800000;
}

static bool fast_off(uint32_t *status)
{
    assert(!cached);
    *status=0;
    return true;
}

static bool sc_command(unsigned cmd, uint32_t lba, uint32_t zero)
{
    assert(cmd=='I' && !zero && !active && !cached && lba>=BASE);
    selected_lba=lba;
    return true;
}

static bool sc_idle(uint32_t *status)
{
    assert(!cached);
    *status=0;
    if (active) {
        if (fail_timeout) return false;
        uint8_t *bytes=cart_bytes(sd_cart, sd_n*512);
        if (fail_sd) {
            bytes[0]^=1; /* Failed SD can modify a subset of its target. */
            *status=0x40000000;
            fail_sd=false;
        } else {
            fill(bytes, selected_lba, sd_n);
        }
        active=false;
    }
    return true;
}

static bool sc_join(uint32_t *status) { return sc_idle(status) && !*status; }

static void data_cache_hit_writeback_invalidate(void *dst, unsigned bytes)
{
    assert(!cached && dst && bytes);
    cached=true;
}

static void account(uint32_t count, uint64_t elapsed, int rc)
{
    ++totals.calls;
    totals.sd += elapsed;
    totals.errors += rc!=0;
    totals.sectors += rc ? 0 : count;
}

static int __real_cart_card_rd_dram(void *dst, uint32_t lba, uint32_t count)
{
    assert(!active && !cached);
    ++sd_calls;
    sd_B += count*512;
    ++pi_calls;
    pi_B += count*512;
    fill(dst,lba,count);
    return 0;
}

static uint32_t demand_lba, demand_count;
static void sc_issue(unsigned cmd, uint32_t target, uint32_t count);
static bool fast_transfer(void *dst, unsigned bytes, fast_stamps *stamps,
                          struct stamps *clocks, uint32_t addr);
/* TRANSPORT */

static void sc_issue(unsigned cmd, uint32_t target, uint32_t count)
{
    assert(cmd=='s' && !active && !cached);
    const size_t pin=resident_find(selected_lba,count);
    if (pin<RESIDENT_COUNT)
        assert(!resident_live[pin] && target==resident_map[pin].cart);
    else {
        assert(target==CART || target==CART+STAGE_SPAN);
        const unsigned bit=1u<<((target-CART)/STAGE_SPAN);
        assert(bit!=live_scratch);
        scratch_mask |= bit;
    }
    (void)cart_bytes(target,count*512);
    sd_cart=target;
    sd_n=count;
    active=true;
    ++sd_calls;
    sd_B += count*512;
}

static bool fast_transfer(void *dst, unsigned bytes, fast_stamps *stamps,
                          struct stamps *clocks, uint32_t addr)
{
    (void)stamps;
    (void)clocks;
    assert(cached && bytes==demand_count*512);
    if (active) {
        assert(addr+bytes<=sd_cart || sd_cart+sd_n*512<=addr);
        ++concurrent;
    }
    const size_t pin=resident_find(demand_lba,demand_count);
    if (pin<RESIDENT_COUNT)
        assert(addr==resident_map[pin].cart);
    else
        assert(addr==CART || addr==CART+STAGE_SPAN);
    const unsigned char *data=cart_bytes(addr,bytes);
    ++pi_calls;
    pi_B += bytes;
    cached=false;
    if (fail_pi) return false;
    for (unsigned i=0;i<bytes;++i)
        assert(data[i]==payload((demand_lba-BASE)*512+i));
    memcpy(dst,data,bytes);
    return true;
}

struct event { unsigned kind, lba, count; uintptr_t dst; };
static struct event trace[1024], reference[2][1024];
static unsigned events, ref_events[2], offers;

static int synthetic_sectors(uint32_t lba, void *dst, uint32_t count)
{
    const bool direct=dst!=disk.bounce && dst!=disk.partial;
    assert(events<1024);
    trace[events++]=(struct event){direct?1:0,lba,count,(uintptr_t)dst};
    demand_lba=lba;
    demand_count=count;
    live_scratch=pending.valid && resident_find(lba,count)==RESIDENT_COUNT
        ? 1u<<pending.page : 0;
    return measured_read(dst,lba,count,direct);
}

static int tb_sd_read_at(uint32_t offset, void *dst, size_t bytes)
{
    return tb_disk_read(&disk,offset,dst,bytes);
}

static int trace_offer(struct ahead_request current, struct ahead_request next)
{
    assert(events+2<=1024);
    trace[events++]=(struct event){2,current.lba,current.count,(uintptr_t)current.dst};
    trace[events++]=(struct event){3,next.lba,next.count,(uintptr_t)next.dst};
    ++offers;
    return tb_dual_offer(current,next);
}
/* HOOK */

static float logits[TB_VOCAB], reference_logits[2][TB_VOCAB];
static void capture(int row, float value)
{
    assert(isfinite(value));
    logits[row]=value;
}

static unsigned snapshot[2][3*(2*D+2*KV+2*KV)];
static unsigned values_checked;
static int winner[2];

static void match_attention(unsigned mode, unsigned n, bool control)
{
    unsigned i=0;
    for (unsigned r=0;r<n;++r) {
#define WORD(v) do { unsigned word=(v); if (control) snapshot[mode][i]=word; \
                     else assert(snapshot[mode][i]==word); ++i; } while (0)
        for (int j=0;j<D;++j) {
            WORD(bits_of(tile[r].residual[j]));
            WORD(bits_of(tile[r].attn.q[j]));
        }
        for (int j=0;j<KV;++j) {
            WORD(bits_of(tile[r].attn.k[j]));
            WORD(bits_of(tile[r].attn.v[j]));
            WORD(keys[0][j/DIM][r][j%DIM]);
            WORD(values[0][j/DIM][r][j%DIM]);
        }
#undef WORD
    }
    if (!control) values_checked+=i+TB_VOCAB;
}

static unsigned fills(void)
{
    unsigned result=0;
    for (size_t i=0;i<RESIDENT_COUNT;++i) result+=resident_live[i];
    return result;
}

static void traverse(unsigned mode, bool control, const char *label)
{
    const unsigned n=mode==0 ? 3 : 1;
    uint64_t sd0=sd_B, pi0=pi_B, sc0=sd_calls, pc0=pi_calls, cc0=concurrent;
    uint64_t h0=resident_hits, f0=resident_fills;
    memset(&disk,0,sizeof disk); /* Only the software retained sector. */
    disk.base=BASE;
    disk.bytes=TB_GGUF_BYTES;
    disk.read=synthetic_sectors;
    reader=tb_sd_read_at;
    events=offers=0;
    position=0;
    memset(tile,0,sizeof tile);
    for (unsigned t=0;t<n;++t)
        for (int i=0;i<D;++i)
            tile[t].residual[i]=((int)((i*17+t*37)%211)-105)*0x1p-8f;
    layers[0]=(struct layer){.q=Q_AT,.k=K_AT,.v=V_AT,.o=O_AT,.attn_norm=ATTN_NORM_AT};
    for (int i=0;i<DIM/2;++i) frequency[i]=(i+1)*0x1p-9f;
    assert(!attention_rows(0,n,0));
    const struct matvec head={tile[0].residual,NULL,NULL};
    const int best=project_as(H_AT,D,TB_VOCAB,&head,1,Q6_K);
    assert(best>=0);
    assert(!plan.valid && !pending.valid && !active && !cached && !fast_error);
    match_attention(mode,n,control);
    if (control) {
        winner[mode]=best;
        memcpy(reference[mode],trace,events*sizeof trace[0]);
        ref_events[mode]=events;
        memcpy(reference_logits[mode],logits,sizeof logits);
    } else {
        assert(winner[mode]==best);
        assert(ref_events[mode]==events && !memcmp(reference_logits[mode],logits,sizeof logits));
        for (unsigned i=0;i<events;++i) {
            struct event a=trace[i], b=reference[mode][i];
            assert(a.kind==b.kind && a.lba==b.lba && a.count==b.count && a.dst==b.dst);
        }
    }
    printf("%s n=%u callbacks=%u offers=%u sd_calls=%"PRIu64" pi_calls=%"PRIu64
           " sd_B=%"PRIu64" pi_B=%"PRIu64" fills=%"PRIu64" hits=%"PRIu64" paired=%"PRIu64"\n",
           label,n,events-2*offers,offers,sd_calls-sc0,pi_calls-pc0,sd_B-sd0,pi_B-pi0,
           resident_fills-f0,resident_hits-h0,concurrent-cc0);
}

static void failures(void)
{
    static _Alignas(64) uint8_t protected[STAGE_SPAN+128];
    void *dst=protected+64;
    const struct resident_span *p=&resident_map[0];
    const struct ahead_request a={dst,BASE+p->sector,p->count};
    const struct ahead_request b={dst,BASE+11,4};
    assert(resident_live[0]);
    const uint64_t before=sd_calls, paired=concurrent;
    memset(protected,0xd5,sizeof protected);
    assert(!tb_dual_offer(a,b) && !synthetic_sectors(a.lba,dst,a.count));
    assert(sd_calls==before+1 && concurrent==paired+1 && active);
    assert(!synthetic_sectors(b.lba,dst,b.count));
    for (unsigned i=0;i<64;++i)
        assert(protected[i]==0xd5 && protected[64+a.count*512+i]==0xd5 &&
               protected[sizeof protected-64+i]==0xd5);

    /* PI failure on a hit invalidates the session's published pins. */
    fail_pi=true;
    assert(synthetic_sectors(a.lba,dst,a.count) && !fills() && !active);
    assert(synthetic_sectors(a.lba,dst,a.count) && sd_calls==before+1);
    transport_cleanup_begin();
    transport_cleanup_end();
    assert(restored);

    /* A failed cold fill must not run PI or allow a hit in the same session. */
    fast_error=0;
    fail_pi=false;
    assert(resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START,RESIDENT_GRANT_END));
    fail_sd=true;
    uint64_t pi=pi_calls;
    assert(synthetic_sectors(a.lba,dst,a.count) && !fills() && pi_calls==pi);
    transport_cleanup_begin();
    assert(!cleanup_blocked);

    /* A still-busy SD owner remains fenced until bounded cleanup succeeds. */
    fast_error=0;
    fail_timeout=true;
    assert(synthetic_sectors(a.lba,dst,a.count) && !fills() && active && pi_calls==pi);
    transport_cleanup_begin();
    transport_cleanup_end();
    assert(cleanup_blocked && !restored && active);
    assert(!resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START,RESIDENT_GRANT_END));
    /* Only the emulator can settle this injected external BUSY. Production
       cleanup retains its blocked result and does not silently rearm. */
    fail_timeout=false;
    uint32_t status;
    assert(sc_idle(&status) && !active && !fills() && cleanup_blocked);
    puts("faults pi_hit=closed sd_partial=closed sd_timeout=fenced mixed_hit_scratch=paired guards=ok");
}

int main(void)
{
    arena=malloc(RESIDENT_GRANT_END-RESIDENT_GRANT_START);
    assert(arena);
    memset(arena,0xce,RESIDENT_GRANT_END-RESIDENT_GRANT_START);
    assert(!resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START+512,RESIDENT_GRANT_END));
    traverse(0,true,"control");
    traverse(1,true,"control");
    assert(scratch_mask==3);
    assert(resident_bind(BASE,TB_GGUF_BYTES,RESIDENT_GRANT_START,RESIDENT_GRANT_END));
    traverse(0,false,"cold");
    const unsigned stored=fills();
    const uint64_t sd0=sd_B, pi0=pi_B;
    traverse(1,false,"later");
    assert(fills()==stored && stored==262 && resident_hits==stored);
    assert(pi_B-pi0==21149184 && sd_B-sd0==3584);
    assert(resident_sectors*512==pi_B-pi0-(sd_B-sd0));
    assert(resident_find(BASE+resident_map[0].sector,resident_map[0].count-1)==RESIDENT_COUNT);
    assert(resident_find(BASE-1,resident_map[0].count)==RESIDENT_COUNT);
    printf("kept_pins=%u kept_B=%"PRIu64" saved_sd_B=%"PRIu64" exact_words=%u\n",
           stored,resident_sectors*512,pi_B-pi0-(sd_B-sd0),values_checked);
    failures();
    free(arena);
    puts("TB_RESIDENT_HOST_OK");
}
