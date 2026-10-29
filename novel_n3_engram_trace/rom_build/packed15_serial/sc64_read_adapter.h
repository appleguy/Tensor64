/* ---- DOM1 / PI helpers ---- */
static bool pi_idle(void)
{
    uint32_t t0 = TICKS_READ();
    while (PIR_STATUS & 3u)
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) return false;
    return true;
}

static void dom1_set(uint32_t lat, uint32_t pwd, uint32_t pgs, uint32_t rls)
{
    PIR_LAT = lat; PIR_PWD = pwd; PIR_PGS = pgs; PIR_RLS = rls;
}

static bool dom1_fast_ok(void)
{
    return PIR_LAT == 5u && PIR_PWD == 5u && PIR_PGS == 15u && PIR_RLS == 1u;
}

/* libcart sc_init sets __cart_dom1 = 0x802F0C05: LAT 5, PWD 0x0C, PGS 0xF, RLS 2. */
static bool acs_get(void)
{
    if (!pi_idle()) return false;
    dom1_set(5u, 0x0Cu, 15u, 2u);
    return true;
}

static void acs_rel(void)
{
    (void)pi_idle();
    dom1_set(5u, 5u, 15u, 1u);
    if (!dom1_fast_ok()) dom1_bad++;
}

/* ---- raw async SC64 interface ---- */
static bool sc_wait_clear(uint32_t *status)
{
    uint32_t t0 = TICKS_READ();
    uint32_t s;
    while ((s = io_read(SC_STATUS)) & SC_BUSY)
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { *status = s; return false; }
    *status = s;
    return true;
}

typedef struct { uint32_t t_set, t_issue, t_all; } issue_t;

/* Returns 0 ok, -1 timeout/PI hang, -2 ERROR bit (err_d0/err_d1 set), -3 issued while busy. */
static int sc_issue_to(uint32_t lba, uint32_t dst, uint32_t count, issue_t *it)
{
    uint32_t st;
    int rc = 0;
    disable_interrupts();
    if (!acs_get()) { enable_interrupts(); return -1; }
    uint32_t t0 = TICKS_READ();
    if (io_read(SC_STATUS) & SC_BUSY) { rc = -3; goto out; }
    io_write(SC_DATA0, lba);
    io_write(SC_STATUS, SC_SD_SECTOR_SET);
    if (!sc_wait_clear(&st)) { rc = -1; goto out; }
    uint32_t t1 = TICKS_READ();
    if (st & SC_ERR) { err_d0 = io_read(SC_DATA0); err_d1 = io_read(SC_DATA1); rc = -2; goto out; }
    io_write(SC_DATA0, dst);
    io_write(SC_DATA1, count);
    io_write(SC_STATUS, SC_SD_READ);
    uint32_t t2 = TICKS_READ();
    if (it) { it->t_set = t1 - t0; it->t_issue = t2 - t1; it->t_all = t2 - t0; }
out:
    acs_rel();
    enable_interrupts();
    return rc;
}

static int sc_issue(uint32_t lba, uint32_t slot, issue_t *it)
{
    return sc_issue_to(lba, SC_BUF + 512u * slot, 1u, it);
}

/* 0 busy, 1 done, -1 hang, -2 ERROR (err_d0/err_d1 set). */
static int sc_poll(void)
{
    disable_interrupts();
    if (!acs_get()) { enable_interrupts(); return -1; }
    uint32_t s = io_read(SC_STATUS);
    int rc = (s & SC_BUSY) ? 0 : 1;
    if (rc == 1 && (s & SC_ERR)) {
        err_d0 = io_read(SC_DATA0); err_d1 = io_read(SC_DATA1); rc = -2;
    }
    acs_rel();
    enable_interrupts();
    return rc;
}

/* Spin sc_poll until done; counts polls. */
static int sc_wait(uint32_t *polls)
{
    uint32_t t0 = TICKS_READ();
    uint32_t n = 0;
    int rc;
    while ((rc = sc_poll()) == 0) {
        n++;
        if (TICKS_READ() - t0 > TIMEOUT_TICKS) { rc = -1; break; }
    }
    if (polls) *polls = n;
    return rc;
}

/* PI DMA BRAM -> RDRAM, then invalidate. slow = ROM-header timing. */
static bool sc_copy(uint8_t *dst, uint32_t slot0, uint32_t nslots, bool slow)
{
    uint32_t bytes = 512u * nslots;
    if (!pi_idle()) return false;
    if (slow) dom1_set(slow_dom1[0], slow_dom1[1], slow_dom1[2], slow_dom1[3]);
    dma_read_raw_async(dst, SC_BUF + 512u * slot0, bytes);
    dma_wait();
    if (slow) {
        dom1_set(5u, 5u, 15u, 1u);
        if (!dom1_fast_ok()) dom1_bad++;
    }
    data_cache_hit_invalidate(dst, bytes);
    return true;
}

