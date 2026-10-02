#include <libdragon.h>

#include <inttypes.h>
#include <limits.h>
#include <malloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model_trace.h"
#include "smol_stream_probe.h"

#define SMOL_PACK_FILE "model_weights.bin"
#define SMOL_PACK_MAGIC "T64SMLI4"
#define SMOL_PACK_HEADER_BYTES 64u
#define SMOL_PACK_BUFFER_BYTES (64u * 1024u)
#define SMOL_PACK_INT4_BYTES (64u * 1024u * 1024u)

#ifndef T64_MODEL_STREAM_PROBE_GENERIC
#define T64_MODEL_STREAM_PROBE_GENERIC 0
#endif

#if !T64_MODEL_STREAM_PROBE_GENERIC
static uint32_t read_be_u32(const uint8_t *bytes)
{
    return ((uint32_t)bytes[0] << 24) |
        ((uint32_t)bytes[1] << 16) |
        ((uint32_t)bytes[2] << 8) | bytes[3];
}

static uint64_t read_be_u64(const uint8_t *bytes)
{
    return ((uint64_t)read_be_u32(bytes) << 32) | read_be_u32(bytes + 4);
}
#endif

static uint32_t sample_signature(const uint8_t *buffer, uint32_t bytes)
{
    uint32_t signature = 2166136261u;
    const uint32_t indices[] = {0u, 1u, bytes / 2u, bytes - 2u, bytes - 1u};
    for (uint32_t i = 0; i < sizeof(indices) / sizeof(indices[0]); ++i)
        signature = (signature ^ buffer[indices[i]]) * 16777619u;
    return signature;
}

static void stream_probe_error(const char *reason, int detail)
{
    debugf("T64BENCH,SMOL_ROM_STREAM_ERROR,%s,%d\n", reason, detail);
    console_set_render_mode(RENDER_MANUAL);
    console_clear();
    printf("SMOL ROM STREAM ERROR\n\n%s\nvalue: %d\n", reason, detail);
    console_render();
}

bool benchmark_smol_rom_stream(void)
{
    int fs_status = benchmark_dfs_init();
    int rom_bytes = dfs_rom_size(SMOL_PACK_FILE);
    debugf("T64BENCH,SMOL_ROM_ASSET,%d,%d\n", fs_status, rom_bytes);
    if (fs_status != DFS_ESUCCESS || rom_bytes <= 0) {
        stream_probe_error("missing_asset_or_dfs_error", fs_status);
        return false;
    }

    int opened = dfs_open(SMOL_PACK_FILE);
    if (opened < 0) {
        stream_probe_error("open_failed", opened);
        return false;
    }
    uint32_t handle = (uint32_t)opened;
    int file_bytes = dfs_size(handle);
    uint8_t header[SMOL_PACK_HEADER_BYTES];
    if (file_bytes != rom_bytes || file_bytes < (int)sizeof(header) ||
        dfs_read(header, 1, sizeof(header), handle) != (int)sizeof(header)) {
        stream_probe_error("size_or_header_read_failed", file_bytes);
        dfs_close(handle);
        return false;
    }

    uint64_t declared_bytes;
    uint32_t data_start;
#if T64_MODEL_STREAM_PROBE_GENERIC
    declared_bytes = (uint64_t)file_bytes;
    data_start = 0;
#else
    declared_bytes = read_be_u64(header + 16);
    data_start = read_be_u32(header + 12);
    bool header_valid = memcmp(header, SMOL_PACK_MAGIC, 8u) == 0 &&
        read_be_u32(header + 8) == 1u &&
        declared_bytes == (uint64_t)file_bytes &&
        read_be_u32(header + 24) == 272u &&
        read_be_u32(header + 28) == 49152u &&
        read_be_u32(header + 32) == 576u &&
        read_be_u32(header + 36) == 30u &&
        read_be_u32(header + 40) == 1536u &&
        read_be_u32(header + 44) == 9u &&
        read_be_u32(header + 48) == 3u &&
        read_be_u32(header + 52) == 64u &&
        data_start >= SMOL_PACK_HEADER_BYTES && data_start < (uint32_t)file_bytes;
    if (!header_valid) {
        stream_probe_error("unexpected_smol_pack_header", 0);
        dfs_close(handle);
        return false;
    }
#endif

    console_set_render_mode(RENDER_MANUAL);
    console_clear();
#if T64_MODEL_STREAM_PROBE_GENERIC
    printf("ROM LARGE-FILE STREAM PROBE\nGeneric large-file mode\n\n");
#else
    printf("ROM LARGE-FILE STREAM PROBE\n\n");
#endif
    printf("File: %" PRIu32 " bytes\n", (uint32_t)file_bytes);
    if (data_start)
        printf("Tensor index: %" PRIu32 " bytes\n", data_start);
    else
        printf("Whole file streamed\n");
#if T64_MODEL_STREAM_PROBE_GENERIC
    printf("Probing high offset, then streaming...\n");
#else
    printf("Probing >64 MiB, then streaming...\n");
#endif
    console_render();

    uint8_t *buffer = malloc(SMOL_PACK_BUFFER_BYTES);
    if (!buffer) {
        stream_probe_error("buffer_allocation_failed", SMOL_PACK_BUFFER_BYTES);
        dfs_close(handle);
        return false;
    }

    uint32_t end_probe_bytes = SMOL_PACK_BUFFER_BYTES;
    if (file_bytes < (int)end_probe_bytes ||
        dfs_seek(handle, file_bytes - (int)end_probe_bytes, SEEK_SET) != DFS_ESUCCESS) {
        stream_probe_error("high_offset_seek_failed", file_bytes);
        free(buffer);
        dfs_close(handle);
        return false;
    }
    uint32_t end_probe_start = TICKS_READ();
    int end_probe_read = dfs_read(buffer, 1, (int)end_probe_bytes, handle);
    uint32_t end_probe_ticks = TICKS_READ() - end_probe_start;
    if (end_probe_read != (int)end_probe_bytes) {
        stream_probe_error("high_offset_read_failed", end_probe_read);
        free(buffer);
        dfs_close(handle);
        return false;
    }
    uint32_t end_signature = sample_signature(buffer, end_probe_bytes);

    if (dfs_seek(handle, 0, SEEK_SET) != DFS_ESUCCESS) {
        stream_probe_error("rewind_failed", 0);
        free(buffer);
        dfs_close(handle);
        return false;
    }

    uint64_t transferred_bytes = 0;
    uint64_t transfer_ticks = 0;
    uint32_t chunks = 0;
    uint32_t rolling_signature = 0;
    while (transferred_bytes < declared_bytes) {
        uint32_t remaining = (uint32_t)(declared_bytes - transferred_bytes);
        uint32_t chunk_bytes = remaining < SMOL_PACK_BUFFER_BYTES ?
            remaining : SMOL_PACK_BUFFER_BYTES;
        uint32_t start = TICKS_READ();
        int actual = dfs_read(buffer, 1, (int)chunk_bytes, handle);
        uint32_t elapsed = TICKS_READ() - start;
        if (actual != (int)chunk_bytes) {
            stream_probe_error("short_stream_read", actual);
            free(buffer);
            dfs_close(handle);
            return false;
        }
        transfer_ticks += elapsed;
        transferred_bytes += chunk_bytes;
        rolling_signature ^= sample_signature(buffer, chunk_bytes) + chunks;
        ++chunks;
    }

    free(buffer);
    dfs_close(handle);
    uint64_t rate_millimbps = transfer_ticks == 0 ? 0 :
        transferred_bytes * (uint64_t)TICKS_PER_SECOND * 1000u /
            transfer_ticks / 1000000u;
    uint32_t guest_seconds_milli = transfer_ticks * 1000u / TICKS_PER_SECOND;
    debugf("T64BENCH,ROM_LARGE_FILE_STREAM,%" PRIu32 ",%" PRIu32 ",%" PRIu32
        ",%" PRIu64 ",%" PRIu64 ",%" PRIu32 ",%" PRIu64 ",%08" PRIx32
        ",%08" PRIx32 ",%" PRIu32 "\n",
        (uint32_t)file_bytes, data_start, end_probe_ticks, transferred_bytes,
        transfer_ticks, guest_seconds_milli, rate_millimbps, end_signature,
        rolling_signature, (uint32_t)get_memory_size());
    console_clear();
    printf("ROM LARGE-FILE STREAM RESULT\n\n");
    printf("File: %" PRIu32 " bytes\n", (uint32_t)file_bytes);
    printf("High-offset ticks: %" PRIu32 "\n", end_probe_ticks);
    printf("Stream ticks: %" PRIu64 "\n", transfer_ticks);
    printf("Guest time: %" PRIu32 ".%03" PRIu32 " s\n",
        guest_seconds_milli / 1000u, guest_seconds_milli % 1000u);
    printf("Rate: %" PRIu64 ".%03" PRIu64 " MB/s\n",
        rate_millimbps / 1000u, rate_millimbps % 1000u);
    printf("Signatures: %08" PRIx32 " / %08" PRIx32 "\n",
        end_signature, rolling_signature);
    printf("RDRAM: %" PRIu32 " bytes\n", (uint32_t)get_memory_size());
    console_render();
#if T64_MODEL_STREAM_PROBE_GENERIC
    return transferred_bytes == declared_bytes;
#else
    return transferred_bytes == declared_bytes && file_bytes > (int)SMOL_PACK_INT4_BYTES;
#endif
}
