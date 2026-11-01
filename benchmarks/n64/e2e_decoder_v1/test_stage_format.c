#include "e2e_core.h"
#include "stage_format.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

const char *const e_stage_names[S_NSTAGE] = {"embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore",
    "aquant", "akey", "asoft", "aval", "afin", "act", "head", "argmax", "engram"};

int main(void) {
    uint64_t ticks[S_NSTAGE];
    for (unsigned i = 0; i < S_NSTAGE; ++i) ticks[i] = UINT64_MAX;
    char line[512];
    assert(e_format_stages(line, sizeof line, UINT_MAX, "prefill", UINT_MAX, ticks));
    size_t len = strlen(line);
    assert(len > 320 && len < sizeof line);
    assert(strstr(line, ",engram=18446744073709551615\n"));
    assert(e_format_stages(line, len + 1, UINT_MAX, "prefill", UINT_MAX, ticks));
    assert(!e_format_stages(line, len, UINT_MAX, "prefill", UINT_MAX, ticks));
    assert(!e_format_stages(line, 1, UINT_MAX, "prefill", UINT_MAX, ticks));
    assert(!e_format_stages(line, sizeof line, 0,
        "a scope deliberately longer than any valid scope and long enough to exceed the capacity of this record when combined with maximum unsigned 64 bit values for all sixteen stages", 0, ticks));
    return 0;
}
