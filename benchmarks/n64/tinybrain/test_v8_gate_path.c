#include <assert.h>
#include <stdalign.h>
#include <string.h>
#include "v8_gate_path.h"
static unsigned reads, projects;
static int read_at(uint32_t offset, void *dst, size_t bytes) {
    (void)offset; ++reads; memset(dst, 0, bytes); return 0;
}
bool tb_pk_prepare(struct tb_pk_input *p, enum tb_pk_format f, const float *v, unsigned n) {
    (void)v; p->format = f; p->cols = n; return f == TB_PK_Q4 && n == 768;
}
bool tb_pk_project(struct tb_pk_sp *s, const struct tb_pk_input *p,
                   const void *data, size_t bytes, unsigned rows, float *out) {
    (void)s; (void)p; (void)data; assert(bytes == 28416 && rows == 64);
    ++projects; for (unsigned i = 0; i < rows; ++i) out[i] = (float)projects;
    return true;
}
bool tb_pk_drain(struct tb_pk_sp *s) { (void)s; return true; }
int main(void) {
    alignas(16) static unsigned char buffer[28672];
    static float input[768], gate[512], up[512];
    static struct tb_pk_input prepared;
    struct tb_pk_sp sp = {0};
    assert(tb_pk_prepare(&prepared, TB_PK_Q4, input, 768));
    assert(v8_gate_up_sync(read_at, 0, 245781504, 0, 0, &prepared, gate, up,
                           512, buffer, sizeof buffer, &sp, 768) == 0);
    assert(reads == 16 && projects == 16 && gate[0] == 1 && up[0] == 9);
    return 0;
}
