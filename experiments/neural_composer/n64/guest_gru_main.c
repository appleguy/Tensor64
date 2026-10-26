/* Ares-only numerical guest for the frozen Neural Composer GRU64 export. */
#include <libdragon.h>
#include <rspq.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "fixedpoint_gru.h"
#include "rsp_i8.h"
#include "../../../benchmarks/n64/crash_recovery.h"
#include "../../../benchmarks/n64/sc64aux.h"

extern const unsigned nc_guest_vector_count;
extern const uint8_t nc_guest_notes[][4];
extern const uint8_t nc_guest_runs[][4];
extern const int8_t nc_guest_initial_hidden[][2][64];

enum {
    NC_GUEST_SRAM_BYTES = 32768,
    NC_GUEST_HEADER_BYTES = 64,
    NC_GUEST_RECORD_BYTES = 2328,
    NC_GUEST_MAX_VECTORS = 8,
};

static uint8_t save[NC_GUEST_SRAM_BYTES] __attribute__((aligned(16)));
static int32_t change_q12[4];
static int32_t pitch_q12[4][128];
static int8_t hidden[2][64];

static void put32(uint8_t *ptr, uint32_t value)
{
    ptr[0] = (uint8_t)(value >> 24);
    ptr[1] = (uint8_t)(value >> 16);
    ptr[2] = (uint8_t)(value >> 8);
    ptr[3] = (uint8_t)value;
}

static void put_i32(uint8_t *ptr, int32_t value)
{
    put32(ptr, (uint32_t)value);
}

static uint32_t checksum(const uint8_t *data, unsigned length)
{
    uint32_t value = 2166136261u;
    for (unsigned i = 0; i < length; i++)
        value = (value ^ data[i]) * 16777619u;
    return value;
}

static int hex_value(char value)
{
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    return -1;
}

static bool parse_model_hash(uint8_t output[32])
{
    for (unsigned i = 0; i < 32; i++) {
        int hi = hex_value(nc_model_checkpoint_sha256[2 * i]);
        int lo = hex_value(nc_model_checkpoint_sha256[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        output[i] = (uint8_t)((hi << 4) | lo);
    }
    return nc_model_checkpoint_sha256[64] == '\0';
}

int main(void)
{
    t64_crash_recovery_install();
    console_init();
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    debug_init_usblog();
    sc64aux_init(NULL);
    rspq_init();
    nc_rsp_i8_init();

    memset(save, 0, sizeof(save));
    memcpy(save, "T64NCG1\0", 8);
    uint8_t *model_hash = save + 28;
    uint32_t completed = 0;
    uint32_t status = 0;
    uint32_t failure_meta = 0;
    unsigned count = nc_guest_vector_count;
    if (count == 0 || count > NC_GUEST_MAX_VECTORS || !parse_model_hash(model_hash))
        status = 1;

    for (unsigned vector = 0; vector < count && status == 0; vector++) {
        uint8_t *record = save + NC_GUEST_HEADER_BYTES + vector * NC_GUEST_RECORD_BYTES;
        const uint8_t *notes = nc_guest_notes[vector];
        const uint8_t *runs = nc_guest_runs[vector];
        memcpy(hidden, nc_guest_initial_hidden[vector], sizeof(hidden));
        memcpy(record, notes, 4);
        memcpy(record + 4, runs, 4);
        memcpy(record + 8, hidden, sizeof(hidden));
        if (!nc_fixedpoint_gru_step(notes, runs, hidden, change_q12, pitch_q12)) {
            status = 2;
            failure_meta = (nc_fixedpoint_failed_call << 8)
                | (nc_fixedpoint_failure_code & 0xffu);
            break;
        }
        memcpy(record + 136, hidden, sizeof(hidden));
        for (unsigned i = 0; i < 4; i++)
            put_i32(record + 264 + i * 4, change_q12[i]);
        for (unsigned i = 0; i < 4 * 128; i++)
            put_i32(record + 280 + i * 4, (&pitch_q12[0][0])[i]);
        completed++;
    }

    uint32_t payload_end = NC_GUEST_HEADER_BYTES + completed * NC_GUEST_RECORD_BYTES;
    put32(save + 8, completed);
    put32(save + 12, count);
    put32(save + 16, NC_GUEST_RECORD_BYTES);
    put32(save + 20, status);
    put32(save + 24, 0);
    put32(save + 60, status == 0 ? nc_fixedpoint_rsp_calls : failure_meta);
    put32(save + 24, checksum(save, payload_end));
    data_cache_hit_writeback(save, sizeof(save));
    dma_write_raw_async(save, 0x08000000u, sizeof(save));
    dma_wait();

    console_clear();
    printf("Tensor64 Composer fixed-point GRU64 guest\n");
    printf("Vectors: %lu / %lu\n", (unsigned long)completed, (unsigned long)count);
    printf("Status: %lu\n", (unsigned long)status);
    printf("Evidence: Ares functional numerical check only\n");
    printf("RESULT: %s\n", completed == count && status == 0 ? "PASS" : "FAIL");
    console_render();
    debugf("T64NCG1,DONE,vectors=%lu,total=%lu,status=%lu\n",
           (unsigned long)completed, (unsigned long)count, (unsigned long)status);
    for (;;) { sc64aux_poll(); wait_ms(10); }
}
