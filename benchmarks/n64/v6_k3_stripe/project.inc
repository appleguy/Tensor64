static void __attribute__((noinline))
project_stripe(const uint8_t *restrict w, float *restrict out)
{
    memset(out,0,STRIPE*sizeof(float));
    for (unsigned g = 0; g < GROUPS; ++g) {
        const float *x = vmap.x + g * GROUP;
        for (unsigned r = 0; r < STRIPE; r += 2, w += 2*BLOCK)
            add_block_pair(w,w+BLOCK,x,&out[r],&out[r+1]);
    }
}
