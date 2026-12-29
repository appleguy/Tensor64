#include <stdint.h>
/* Conditional byte addresses. The runtime must revalidate its grant. */
static const uint8_t mr_quota[12] = {3,3,3,3,2,2,3,2,2,3,3,3};
static const uint32_t mr_slot_bytes[12] = {784384u,686080u,686080u,784384u,686080u,686080u,784384u,686080u,686080u,784384u,784384u,784384u};
static const uint32_t mr_slot_payload[12][4] = {
    {0x12020800u, 0x120e0800u, 0x11b40800u},
    {0x12ec0800u, 0x12f68800u, 0x13010800u},
    {0x130b8800u, 0x13160800u, 0x13208800u},
    {0x11c00800u, 0x11cc0800u, 0x11d80800u},
    {0x132b0800u, 0x13358800u},
    {0x13400800u, 0x134a8800u},
    {0x11e40800u, 0x11f00800u, 0x10101000u},
    {0x13550800u, 0x135f8800u},
    {0x136a0800u, 0x13748800u},
    {0x101c1000u, 0x10281000u, 0x10341000u},
    {0x10401000u, 0x104c1000u, 0x10581000u},
    {0x10641000u, 0x10701000u, 0x12e00800u},
};
