#include "row_reader.h"
#include <limits.h>

static uint32_t be32(const uint8_t *p) {
    return ((uint32_t)p[0]<<24) | ((uint32_t)p[1]<<16) | ((uint32_t)p[2]<<8) | p[3];
}
uint32_t t64_crc32(const uint8_t *data, size_t len) {
    uint32_t c = UINT32_C(0xffffffff);
    size_t i; unsigned bit;
    for (i=0; i<len; ++i) {
        c ^= data[i];
        for (bit=0; bit<8; ++bit) c = (c>>1) ^ ((0u-(c&1u)) & UINT32_C(0xedb88320));
    }
    return c ^ UINT32_C(0xffffffff);
}
static int manifest_ok(const t64_row_manifest *m) {
    return m && m->count && m->extent_sectors == m->count &&
        m->card_first <= m->card_last && m->first_lba >= m->card_first &&
        m->first_lba <= m->card_last && m->count-1 <= m->card_last-m->first_lba;
}
t64_row_status t64_row_manifest_decode(t64_row_manifest *out, const uint8_t *w, size_t len) {
    t64_row_manifest tmp;
    if (!out || !w) return T64_ROW_ARGUMENT;
    if (len != T64_MANIFEST_BYTES || be32(w)!=UINT32_C(0x54363452) ||
        be32(w+4)!=1 || be32(w+8)!=T64_ROW_BYTES || be32(w+12)!=T64_SECTOR_BYTES)
        return T64_ROW_MANIFEST;
    tmp.count=be32(w+16); tmp.first_lba=be32(w+20); tmp.extent_sectors=be32(w+24);
    tmp.card_first=be32(w+28); tmp.card_last=be32(w+32);
    if (!manifest_ok(&tmp)) return T64_ROW_MANIFEST;
    *out=tmp; return T64_ROW_OK;
}
t64_row_status t64_row_validate(const uint8_t *s, size_t len) {
    size_t i;
    if (!s) return T64_ROW_ARGUMENT;
    if (len != T64_SECTOR_BYTES) return T64_ROW_SHORT;
    for (i=T64_ROW_BYTES; i<T64_SECTOR_BYTES-4; ++i) if (s[i]) return T64_ROW_INTEGRITY;
    if (t64_crc32(s,T64_SECTOR_BYTES-4)!=be32(s+T64_SECTOR_BYTES-4)) return T64_ROW_INTEGRITY;
    return T64_ROW_OK;
}
t64_row_status t64_row_fetch(const t64_row_manifest *m, uint32_t token, uint8_t *stage,
    size_t stage_size, t64_fetch_sector fetch, void *ctx, uint32_t timeout_ms, uint32_t trusted_first, uint32_t trusted_last, const uint8_t **row) {
    t64_row_status status; size_t actual=0;
    if (!row) return T64_ROW_ARGUMENT;
    *row=NULL;
    if (!stage || !fetch || stage_size<T64_SECTOR_BYTES || !timeout_ms) return T64_ROW_ARGUMENT;
    if (!manifest_ok(m) || trusted_first>trusted_last || m->card_first!=trusted_first ||
        m->card_last!=trusted_last) return T64_ROW_MANIFEST;
    if (token>=m->count) return T64_ROW_BOUNDS;
    status=fetch(ctx,m->first_lba+token,stage,T64_SECTOR_BYTES,timeout_ms,&actual);
    if (status!=T64_ROW_OK) return status==T64_ROW_TIMEOUT ? status : T64_ROW_BACKEND;
    if (actual!=T64_SECTOR_BYTES) return T64_ROW_SHORT;
    status=t64_row_validate(stage,actual);
    if (status==T64_ROW_OK) *row=stage;
    return status;
}
