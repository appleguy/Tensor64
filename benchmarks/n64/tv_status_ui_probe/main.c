/* Ares-only layout probe for the t64_status workload band: a long generated-text
 * tail at three progress points, then DONE. Fonts come from the ROM DFS
 * (T64_STATUS_FONTS_ROMFS), not the SC64 SD card. */
#include <libdragon.h>
#include <string.h>
#include "common/t64_status.h"

#ifndef T64_BUILD_SHA
#define T64_BUILD_SHA "00000000"
#endif

static const char *const story =
    "The old lighthouse keeper climbed the spiral stairs one more time, counting each step "
    "as he had every evening for forty years. At the top the lamp waited, patient and cold. "
    "He wiped the glass, trimmed the wick, and watched the sea turn from silver to slate. "
    "Somewhere beyond the horizon a ship was listening for his light, and tonight it would "
    "not be disappointed.";

int main(void) {
    t64_status_init("falcon tv ui", T64_BUILD_SHA);
    t64_status_data d = {.phase = "LOAD", .tokens = 64};
    t64_status_update(&d);
    wait_ms(1000);

    static const unsigned cut[3] = {90, 230, 0};
    static const unsigned tok[3] = {12, 40, 64};
    static char buf[512];
    for (int i = 0; i < 3; i++) {
        size_t n = cut[i] ? cut[i] : strlen(story);
        memcpy(buf, story, n);
        buf[n] = '\0';
        d.phase = i == 2 ? "DONE" : "DECODE";
        d.token = tok[i];
        d.text = buf;
        d.measured_tokens = tok[i];
        d.total_ticks = (uint64_t)tok[i] * (TICKS_PER_SECOND * 17 / 10);
        t64_status_update(&d);
        wait_ms(2000);
    }
    d.phase = "DECODE"; d.token = 30; d.text = NULL; d.verification = "bank SHA ok";
    t64_status_update(&d);
    for (;;) wait_ms(1000);
}
