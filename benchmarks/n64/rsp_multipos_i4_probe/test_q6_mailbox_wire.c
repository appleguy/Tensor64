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
    summary->run_token = 0x1122334455667788ull;
    for (unsigned address = 0; address < T64Q6_MBOX_ADDRESS_COUNT; ++address)
        summary->addresses_physical24[address] = 0x1000u + address * 0x1000u;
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
    assert(t64q6mb_get32(sram, 16) == 1000u);
    assert(t64q6mb_get32(sram, 17) == 1001u);
    assert(t64q6mb_get32(sram, 18) == 1002u);
    assert(t64q6mb_get32(sram, 19) == 0xABC00000u);
    assert(t64q6mb_get32(sram, 20) == 0xABC00002u);
    assert(t64q6mb_run_token(sram) == 0x1122334455667788ull);
    assert(t64q6mb_get32(sram, 43) == T64Q6_MBOX_ADDRESS_COUNT);
    assert(t64q6mb_get32(sram, 44) == 4u);
    assert(t64q6mb_get32(sram, 45) == 1u);
    assert(t64q6mb_get32(sram, 46) == T64Q6_MBOX_PAYLOAD_Q6M2);
    for (unsigned address = 0; address < T64Q6_MBOX_ADDRESS_COUNT; ++address)
        assert(t64q6mb_get32(sram, T64Q6_MBOX_ADDRESSES_WORD + address) ==
               summary.addresses_physical24[address]);
    assert(t64q6mb_get32(sram, 47) == t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));
    assert(t64q6mb_get32(sdram, 4) == T64Q6_MBOX_SDRAM);
    assert(t64q6mb_get32(sdram, 47) == t64q6mb_fnv1a(sdram, T64Q6_MBOX_BYTES - 4u));
    for (unsigned word = 0; word < T64Q6_MBOX_WORDS; ++word)
        if (word != 4u && word != 47u)
            assert(t64q6mb_get32(sram, word) == t64q6mb_get32(sdram, word));
    assert(t64q6mb_record_valid(sram, T64Q6_MBOX_SRAM));
    uint64_t next_token = 0;
    assert(t64q6mb_next_run_token(sram, sdram, &next_token));
    assert(next_token == 0x1122334455667789ull);

    summary.run_token += 1u;
    t64q6mb_build(sram, T64Q6_MBOX_SRAM, &summary);
    summary.run_token += 1u;
    t64q6mb_build(sdram, T64Q6_MBOX_SDRAM, &summary);
    assert(t64q6mb_next_run_token(sram, sdram, &next_token));
    assert(next_token == summary.run_token + 1u);
    sram[47] ^= 1u;
    assert(t64q6mb_next_run_token(sram, sdram, &next_token));
    assert(next_token == summary.run_token + 1u);
    sdram[47] ^= 1u;
    assert(t64q6mb_next_run_token(sram, sdram, &next_token));
    assert(next_token == 1u);

    summary.status_flags = 0;
    summary.failure_code = T64Q6_MBOX_FAIL_CANDIDATE;
    t64q6mb_build(sram, T64Q6_MBOX_SRAM, &summary);
    assert(t64q6mb_get32(sram, 12) == ((128u << 4) | (T64Q6_MBOX_FAIL_CANDIDATE << 12)));
    assert(t64q6mb_get32(sram, 13) == 0xFFFFFFFFu);
    assert(t64q6mb_get32(sram, 47) == t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));

    summary.run_token = UINT64_MAX;
    t64q6mb_build(sram, T64Q6_MBOX_SRAM, &summary);
    assert(!t64q6mb_next_run_token(sram, sdram, &next_token));

    sram[4] ^= 1u;
    assert(t64q6mb_get32(sram, 47) != t64q6mb_fnv1a(sram, T64Q6_MBOX_BYTES - 4u));
    printf("PASS Q6 T64MBOX1 v2: fresh generation, bound addresses, checksum and explicit failure\n");
    return 0;
}
