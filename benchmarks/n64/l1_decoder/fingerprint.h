/* Compare the first differing projection under an optional debug build.
 * Hash binary32 words independent of byte order. The oracle equates both
 * signs of zero internally. Final-logit CRCs are still bitwise. */
static uint32_t l1_hash_vector(const float *x,unsigned n) {
    uint32_t h=0x811c9dc5u;
    for (unsigned i=0;i<n;i++) {
        uint32_t bits;
        memcpy(&bits,x+i,4);
        if ((bits<<1)==0) bits=0;
        h=(h^bits)*16777619u;
    }
    return h;
}
