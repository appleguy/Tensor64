/* The state after all but the last token of a built-in prompt, stored in the ROM by mkrom.py --state (made by host_state.c), so that the demo need not read the prompt again.
 * File, big-endian: "N1STATE1", count, 0, N1_IMAGE (64 bytes), then {offset, positions} per prompt.
 * Per prompt: ids[128] (16 bits), raw[4][256], for 18 layers ks[4][32] and vs[4][32], then the cache blocks for positions 0 to 15 (and 16 to 31) */
#define N1_ST_POS 32
#define N1_ST_HEAD (256 + 4096 + 18 * 1024)
#define N1_ST_BLKS(n) (((n) + 15) / 16 * N1_KVN * (int)sizeof(n1_kvb))
#ifndef N1_STATE_HOST
#define N1_ST_OFF (IN_OFF + 0x40000u)
/* where prompt q's stored state is, 0 if there is none for exactly these ids and weights. Its head is then in area; what area held is given up */
static uint32_t n1_state_find(int q, const uint16_t *ids, int n) {
    static uint32_t h[64] A16; static const char im[64] = N1_IMAGE; if (n < 1 || n > N1_ST_POS || q > 20) return 0;
    n1_read(h, N1_ST_OFF, sizeof h); if (memcmp(h, "N1STATE1", 8) || q >= (int)h[2] || memcmp(h + 4, im, 64) || h[21 + 2 * q] != (uint32_t)n) return 0;
    uint32_t at = N1_ST_OFF + h[20 + 2 * q]; ld_pause(); den_next = -1; n1_read(area, at, N1_ST_HEAD); return memcmp(area, ids, 2 * n) ? 0 : at;
}
/* n1_st as after the first n tokens of prompt q; 0 if that is not in the ROM */
static int n1_state_load(int q, const uint16_t *ids, int n) {
    uint32_t at = n1_state_find(q, ids, n); if (!at) return 0; const float *f = (const float *)(area + 256); memcpy(n1_st->ids, ids, 2 * n); memcpy(n1_st->raw, f, 4096); f += 1024;
    for (int i = 0; i < 18; i++) { n1_kv *k = n1_st->kv + i; for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->ks[h], f, 4 * n); for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->vs[h], f, 4 * n); }
    n1_read(UncachedAddr(kvm), at + N1_ST_HEAD, N1_ST_BLKS(n)); n1_st->n = n; return 1;
}
#ifdef SELFTEST
/* compares the stored state with n1_st after n tokens: -1 none stored, else the number of differences */
static int n1_state_diff(int q, const uint16_t *ids, int n) {
    uint32_t at = n1_state_find(q, ids, n); if (!at) return -1; int bad = memcmp(n1_st->ids, ids, 2 * n) != 0; const uint32_t *f = (const uint32_t *)(area + 256); bad += memcmp(n1_st->raw, f, 4096) != 0; f += 1024;
    for (int i = 0; i < 18; i++) for (int w = 0; w < 2; w++) for (int h = 0; h < 4; h++, f += N1_ST_POS) bad += memcmp(w ? n1_st->kv[i].vs[h] : n1_st->kv[i].ks[h], f, 4 * n) != 0;
    n1_kvb *b = (n1_kvb *)(area + ((N1_ST_HEAD + 15) & ~15)); n1_read(b, at + N1_ST_HEAD, N1_ST_BLKS(n));
    for (int i = 0; i < 18; i++) for (int t = 0; t < n; t++) { const n1_kvb *x = b + N1_KVN * (t >> 4) + i, *y = (const n1_kvb *)UncachedAddr(n1_st->kv[i].b + N1_KVN * (t >> 4));
        for (int h = 0; h < 4; h++) for (int j = 0; j < 64; j++) bad += (x->k[h][t >> 3 & 1][j][t & 7] != y->k[h][t >> 3 & 1][j][t & 7]) + (x->v[h][j >> 3][t & 15][j & 7] != y->v[h][j >> 3][t & 15][j & 7]); }
    return bad;
}
#endif
#endif
