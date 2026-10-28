#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "q6_mailbox_wire.h"

static void fill_summary(t64q6_mailbox_summary_t *summary)
{
    memset(summary, 0, sizeof(*summary));
    summary->cp0_count = 0x12345678u;
    summary->sample_count = 128;
    summary->status_flags = T64Q6_MBOX_STATUS_SUCCESS;
    for (unsigned m = 0; m < 4; ++m)
        for (unsigned schedule = 0; schedule < 3; ++schedule) {
            summary->median_ticks[m][schedule] = 1000u + m * 100u + schedule;
            summary->output_digest[m][schedule] = 0xABC00000u + m * 16u + schedule;
        }
}

int main(void)
{
    uint8_t sram[T64Q6_MBOX_BYTES];
    uint8_t sdram[T64Q6_MBOX_BYTES];
    t64q6_mailbox_summary_t summary;
    fill_summary(&summary);
    t64q6mb_build(sram, T64Q6_MBOX_SRAM, &summary);
    t64q6mb_build(sdram, T64Q6_MBOX_SDRAM, &summary);

    assert(t64q6mb_get32(sram, 0) == 0x5436344Du);
    assert(t64q6mb_get32(sram, 1) == 0x424F5831u);
    assert(t64q6mb_get32(sram, 2) == 2u);
    assert(t64q6mb_get32(sram, 3) == T64Q6_MBOX_SEQUENCE);
    assert(t64q6mb_get32(sram, 4) == T64Q6_MBOX_SRAM);
    assert(t64q6mb_get32(sram, 5) == T64Q6_MBOX_BYTES);
    assert(t64q6mb_get32(sram, 6) == 0x12345678u);
    assert(t64q6mb_get32(sram, 10) == (2u ^ 0xC0DEC0DEu));
    assert(t64q6mb_get32(sram, 11) == 0xFFFFFFFDu);
    assert(t64q6mb_get32(sram, 12) == (T64Q6_MBOX_STATUS_SUCCESS | (128u << 4)));
    assert(t64q6mb_get32(sram, 13) == 0xFFFFFFFFu);
    assert(t64q6mb_get32(sram, 14) == 0x53435632u);
    assert(t64q6mb_get32(sram, 15) == 0x54424C32u);
    assert(t64q6mb_get32(sram, 44) == 4u);
    assert(t64q6mb_get32(sram, 45) == 1u);
    assert(t64q6mb_get32(sram, 46) == 0x51364D31u);
    assert(t64q6mb_get32(sram, 47) == t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));
    assert(t64q6mb_get32(sdram, 4) == T64Q6_MBOX_SDRAM);
    assert(t64q6mb_get32(sdram, 47) == t64q6mb_fnv1a(sdram, T64Q6_MBOX_BYTES - 4u));
    for (unsigned word = 0; word < T64Q6_MBOX_WORDS; ++word)
        if (word != 4u && word != 47u)
            assert(t64q6mb_get32(sram, word) == t64q6mb_get32(sdram, word));

    summary.status_flags = 0;
    summary.failure_code = T64Q6_MBOX_FAIL_CANDIDATE;
    t64q6mb_build(sram, T64Q6_MBOX_SRAM, &summary);
    assert(t64q6mb_get32(sram, 12) == ((128u << 4) | (T64Q6_MBOX_FAIL_CANDIDATE << 12)));
    assert(t64q6mb_get32(sram, 13) == 0xFFFFFFFFu);
    assert(t64q6mb_get32(sram, 47) == t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));

    sram[4] ^= 1u;
    assert(t64q6mb_get32(sram, 47) != t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));
    printf("PASS Q6 T64MBOX1 v2: bounded sequence, dual target, checksum and explicit failure\n");
    return 0;
}
