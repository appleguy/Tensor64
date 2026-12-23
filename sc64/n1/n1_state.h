/* The state after all but the last token of a built-in prompt, stored in the ROM by mkrom.py --state (made by host_state.c), so that the demo need not read the prompt again.
 * File, big-endian: "N1STATE1", count, 0, N1_IMAGE (64 bytes), then {offset, positions} per prompt.
 * Per prompt: ids[128] (16 bits), raw[4][N1_FEAT], for N1_KVN layers ks[4][32] and vs[4][32], then the cache blocks for positions 0 to 15 (and 16 to 31) */
#define N1_ST_POS 32
#define N1_ST_ASK 5     /* every typed question starts "Question:", five pieces; their state is stored as prompt NPROMPT's (the typed one) */
#define N1_ST_RAW (16 * N1_FEAT)            /* bytes of raw[4][N1_FEAT] */
#define N1_ST_HEAD (256 + N1_ST_RAW + N1_KVN * 1024)
#define N1_ST_BLKS(n) (((n) + 15) / 16 * N1_KVN * (int)sizeof(n1_kvb))
#ifndef N1_STATE_HOST
#ifdef N1_EMU   /* the emulator's replayed SD rows follow the inputs (about 400 KB), so its states start further on; mkrom.py finds the mark in the ELF */
static volatile const char n1_emu_gap[] = "N1EMUGAP";
#define N1_ST_OFF (IN_OFF + 0x100000u + (n1_emu_gap[0] - 'N'))
#else
#define N1_ST_OFF (IN_OFF + 0x40000u)
#endif
#define N1_ST_CARD 1u                       /* n1_state_find's value when the prompt's state came from the card and is in area */
/* The states lie behind the program in the ROM. A ROM they do not fit (mkrom.py then leaves them out) reads the same bytes from a file on the card,
 * t64n1/states-<image>.bin (no drive prefix: this is FatFs itself, which refuses "sd:"), one prompt's state at its start. n1_st_file: n bytes from offset o of the file to the start of area, 0 if it cannot. */
#ifdef N1_EMU                               /* the emulator has no card: the ROM's copy stands in for the file */
static int n1_st_file(uint32_t o, uint32_t n) { n1_read(area, N1_ST_OFF + o, n); return 1; }
#else
static int n1_st_file(uint32_t o, uint32_t n) {     /* whole sectors, so that they go straight to their place; the file object is in area too */
    FIL *f = (FIL *)area; uint8_t *d = area + ((sizeof *f + 15) & ~15u); uint32_t skew = o & 511; UINT got = 0;
    ld_pause(); pi_disarm(); cfg_dirty = 1; if (f_open(f, "t64n1/states-" N1_IMAGE ".bin", FA_READ) != FR_OK) { data_cache_hit_writeback_invalidate(area, sizeof *f); return 0; }
    int ok = f_lseek(f, o - skew) == FR_OK && f_read(f, d, (skew + n + 511) & ~511u, &got) == FR_OK && got >= skew + n; f_close(f);
    if (ok) memmove(area, d + skew, n);
    data_cache_hit_writeback_invalidate(area, (d - area) + ((skew + n + 511) & ~511u));   /* the expert loader DMAs here with no cache operation: leave no dirty line */
    return ok;
}
#endif
/* where prompt q's stored state is, 0 if there is none for exactly these ids and weights. Its head is then in area; what area held is given up */
static uint32_t n1_state_find(int q, const uint16_t *ids, int n) {
    static uint32_t h[64] A16; static const char im[64] = N1_IMAGE; if (n < 1 || n > N1_ST_POS || q > 20) return 0;
    n1_read(h, N1_ST_OFF, sizeof h); int card = memcmp(h, "N1STATE1", 8) != 0;    /* mkrom.py wipes this mark when it leaves the states out */
    if (card) { den_next = -1; if (!n1_st_file(0, sizeof h)) return 0; memcpy(h, area, sizeof h); }
    if (memcmp(h, "N1STATE1", 8) || q >= (int)h[2] || memcmp(h + 4, im, 64) || h[21 + 2 * q] != (uint32_t)n) return 0;
    ld_pause(); den_next = -1; if (card) return n1_st_file(h[20 + 2 * q], N1_ST_HEAD + N1_ST_BLKS(n)) && !memcmp(area, ids, 2 * n) ? N1_ST_CARD : 0;
    uint32_t at = N1_ST_OFF + h[20 + 2 * q]; n1_read(area, at, N1_ST_HEAD); return memcmp(area, ids, 2 * n) ? 0 : at;
}
/* n1_st as after the first n tokens of prompt q; 0 if that is not in the ROM */
static int n1_state_load(int q, const uint16_t *ids, int n) {
    uint32_t at = n1_state_find(q, ids, n); if (!at) return 0; const float *f = (const float *)(area + 256); memcpy(n1_st->ids, ids, 2 * n); memcpy(n1_st->raw, f, N1_ST_RAW); f += N1_ST_RAW / 4;
    for (int i = 0; i < N1_KVN; i++) { n1_kv *k = n1_st->kv + i; for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->ks[h], f, 4 * n); for (int h = 0; h < 4; h++, f += N1_ST_POS) memcpy(k->vs[h], f, 4 * n); }
    if (at == N1_ST_CARD) memcpy(UncachedAddr(kvm), area + N1_ST_HEAD, N1_ST_BLKS(n)); else n1_read(UncachedAddr(kvm), at + N1_ST_HEAD, N1_ST_BLKS(n));
    n1_st->n = n; return 1;
}
#ifdef SELFTEST
/* compares the stored state with n1_st after n tokens: -1 none stored, else the number of differences */
static int n1_state_diff(int q, const uint16_t *ids, int n) {
    uint32_t at = n1_state_find(q, ids, n); if (!at) return -1; int bad = memcmp(n1_st->ids, ids, 2 * n) != 0; const uint32_t *f = (const uint32_t *)(area + 256); bad += memcmp(n1_st->raw, f, N1_ST_RAW) != 0; f += N1_ST_RAW / 4;
    for (int i = 0; i < N1_KVN; i++) for (int w = 0; w < 2; w++) for (int h = 0; h < 4; h++, f += N1_ST_POS) bad += memcmp(w ? n1_st->kv[i].vs[h] : n1_st->kv[i].ks[h], f, 4 * n) != 0;
    n1_kvb *b = (n1_kvb *)(area + ((N1_ST_HEAD + 15) & ~15)); if (at != N1_ST_CARD) n1_read(b, at + N1_ST_HEAD, N1_ST_BLKS(n));    /* from the card they are there already */
    for (int i = 0; i < N1_KVN; i++) for (int t = 0; t < n; t++) { const n1_kvb *x = b + N1_KVN * (t >> 4) + i, *y = (const n1_kvb *)UncachedAddr(n1_st->kv[i].b + N1_KVN * (t >> 4));
        for (int h = 0; h < 4; h++) for (int j = 0; j < 64; j++) bad += (x->k[h][t >> 3 & 1][j][t & 7] != y->k[h][t >> 3 & 1][j][t & 7]) + (x->v[h][j >> 3][t & 15][j & 7] != y->v[h][j >> 3][t & 15][j & 7]); }
    return bad;
}
#endif
#endif
