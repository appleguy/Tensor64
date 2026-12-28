enum {
    SCRATCH = 0x5ee000, SCRATCH_END = 0x5f4000,
    QK_OUT = 0x5f0a00, V_OUT = 0x5f2200, RAW = 0x5f2d60,
    RAW_LEASE = MAX_TILES * sizeof(slot),
    LAND_LINES = (Q_BYTES + 4*V_BYTES + 10*TRAIN_GUARD)/16,
    SCRATCH_LINES = (SCRATCH_END-SCRATCH)/16,
    Q_LINES = 24*32/16, V_LINES = V_BYTES/16, V_MIN_LINES = 8192/16,
    FULL_LINES = 16*Q_LINES + 3*V_LINES
};
_Static_assert(LAND_LINES==14872 && FULL_LINES==10560, "owner visit totals");
_Static_assert(SCRATCH+offsetof(__typeof__(vmap),x)==0x5efd00, "direct X");
_Static_assert(SCRATCH+sizeof vmap<=QK_OUT-64 &&
               QK_OUT+N_QK*ROWS*sizeof(float)+64<=V_OUT-64 &&
               V_OUT+4*ROWS*sizeof(float)+64<=RAW-64 &&
               RAW+RAW_LEASE+64<=SCRATCH_END, "disjoint guarded scratch");
_Static_assert((RAW+offsetof(slot,words))%8192==0xd70 &&
               (RAW+24*sizeof(slot))%8192==0x1660, "SP raw return color");

static bool owned_geometry(void)
{
    for (unsigned i=0;i<5;++i) {
        if (SCRATCH < landing[i]+capacity[i]+TRAIN_GUARD &&
            landing[i]-TRAIN_GUARD < SCRATCH_END)
            return false;
    }
    return true;
}
