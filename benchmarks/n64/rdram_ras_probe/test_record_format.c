#include "record_format.h"

#include <stdint.h>

int main(int argc, char **argv)
{
    const char *build_id = argc > 1 ? argv[1] :
        "ras-pak-explicit-restore-4-to-2-candidate-dwell-meta-deadbeef01";
    char record[T64_RAS_RECORD_BUFFER_SIZE];
    size_t length = 0;
    t64_ras_record_status status = t64_ras_format_record(
        record, sizeof(record), &length, T64_RAS_META_FORMAT,
        1u, build_id,
        UINT32_C(0x040a1c10), UINT32_C(0x040a0810), UINT32_C(0x04080810), UINT32_C(0x08080810),
        46875000u, UINT32_C(8388608), UINT32_C(0x00000b00), UINT32_C(0x00000000),
        UINT32_C(0x00000636), UINT32_C(0x00000032), UINT32_C(0x00000000), 3u, 7u);
    if (status != T64_RAS_RECORD_OK || length != strlen(record)) return 1;

    char old_capacity[480];
    char scratch[T64_RAS_RECORD_BUFFER_SIZE];
    if (t64_ras_format_record(old_capacity, sizeof(old_capacity), NULL, T64_RAS_META_FORMAT,
            1u, build_id,
            UINT32_C(0x040a1c10), UINT32_C(0x040a0810), UINT32_C(0x04080810), UINT32_C(0x08080810),
            46875000u, UINT32_C(8388608), UINT32_C(0x00000b00), UINT32_C(0x00000000),
            UINT32_C(0x00000636), UINT32_C(0x00000032), UINT32_C(0x00000000), 3u, 7u)
        != T64_RAS_RECORD_TOO_LONG) return 2;

    if (t64_ras_format_record(scratch, sizeof(scratch), NULL, "T64RAS,META,missing_newline")
        != T64_RAS_RECORD_MISSING_NEWLINE) return 3;
    if (t64_ras_format_record(scratch, sizeof(scratch), NULL, "T64RAS,META,embedded\nnewline\n")
        != T64_RAS_RECORD_EMBEDDED_NEWLINE) return 4;

    return fwrite(record, 1, length, stdout) == length ? 0 : 5;
}
