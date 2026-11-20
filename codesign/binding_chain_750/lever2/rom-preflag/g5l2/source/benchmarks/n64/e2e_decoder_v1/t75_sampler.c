#include "t75_sampler.h"
#include <limits.h>
#include <string.h>
static bool valid(const t64_t75 *s) {
    return s && s->vocab && s->vocab <= T64_T75_MAX_VOCAB;
}
bool t64_t75_init(t64_t75 *s, unsigned vocab) {
    if (!s || !vocab || vocab > T64_T75_MAX_VOCAB) return false;
    memset(s,0,sizeof(*s)); s->vocab=vocab; return true;
}
bool t64_t75_observe(t64_t75 *s, unsigned token) {
    if (!valid(s) || token >= s->vocab) return false;
    s->seen[token >> 3] |= (uint8_t)(1u << (token & 7)); return true;
}
bool t64_t75_observe_many(t64_t75 *s, const unsigned *ids, size_t count) {
    if (!valid(s) || (count && !ids)) return false;
    for (size_t i=0; i<count; i++) if (ids[i]>=s->vocab) return false;
    for (size_t i=0; i<count; i++) s->seen[ids[i]>>3] |= (uint8_t)(1u << (ids[i]&7));
    return true;
}
bool t64_t75_select(const t64_t75 *s, const int32_t *q, unsigned count, unsigned *winner) {
    if (!valid(s) || !q || !winner || count != s->vocab) return false;
    int64_t best=INT64_MIN; unsigned best_id=0;
    for (unsigned i=0; i<count; i++) {
        bool seen=(s->seen[i>>3] & (1u << (i&7))) != 0;
        int factor=seen ? (q[i]>0 ? 100 : 169) : 130;
        int64_t rank=(int64_t)q[i]*factor;
        if (rank>best) { best=rank; best_id=i; }
    }
    *winner=best_id; return true;
}
