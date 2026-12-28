static uint8_t train_v_byte(unsigned row, unsigned offset, unsigned band)
{
    return payload_byte(((row+(band-V0)*13u)%ROWS)*STRIDE+offset,band!=V0);
}

static uint8_t v_byte(unsigned off, unsigned band)
{
    const unsigned block=off/BLOCK;
    const unsigned row=block/(STRIPE*GROUPS)*STRIPE+block%STRIPE;
    return train_v_byte(row,(block/STRIPE%GROUPS)*BLOCK+off%BLOCK,band);
}

static unsigned expected_byte(unsigned band, unsigned off)
{
    return is_v(band) ? v_byte(off,band) : expected_k_byte(off);
}

static unsigned verify_v(unsigned band, const float *out)
{
    unsigned bad=0;
    for (unsigned r=0; r<ROWS; ++r) {
        uint8_t native_row[STRIDE];
        for (unsigned j=0; j<STRIDE; ++j)
            native_row[j]=train_v_byte(r,j,band);
        bad+=bits(oracle_row(native_row,vmap.x))!=bits(out[r]);
    }
    return bad;
}

/* Same per-result dependency order as the V6VB stripe. Stripe initialization
 * occurs once at g=0, and later group slices resume the live partial rows. */
static void __attribute__((noinline))
project_groups(const uint8_t *restrict w, float *restrict out, unsigned first_group)
{
    if (!first_group)
        memset(out,0,STRIPE*sizeof(float));
    w+=first_group*STRIPE*BLOCK;
    for (unsigned g=first_group; g<first_group+8; ++g) {
        const float *x=vmap.x+g*GROUP;
        for (unsigned r=0; r<STRIPE; r+=2,w+=2*BLOCK)
            add_block_pair(w,w+BLOCK,x,&out[r],&out[r+1]);
    }
}
