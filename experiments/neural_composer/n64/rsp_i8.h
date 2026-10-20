#ifndef T64_COMPOSER_RSP_I8_H
#define T64_COMPOSER_RSP_I8_H
#include <stdint.h>
#include <stdbool.h>
enum { NC_RSP_K=64, NC_RSP_N=8, NC_RSP_WEIGHTS=NC_RSP_K*NC_RSP_N };
/* Host packing layout: one i16 x per K, eight i16 W lanes for each K.
 * output planar big-endian signed32: md[8] then hi[8]. */
void nc_rsp_i8_pack(const int8_t x[NC_RSP_K],
                    const int8_t w[NC_RSP_WEIGHTS],
                    int16_t xp[NC_RSP_K], int16_t wp[NC_RSP_WEIGHTS]);
void nc_rsp_i8_reference(const int8_t x[NC_RSP_K],
                         const int8_t w[NC_RSP_WEIGHTS], int32_t out[NC_RSP_N]);
void nc_rsp_i8_unpack(const uint16_t planar[2*NC_RSP_N], int32_t out[NC_RSP_N]);
void nc_rsp_i8_init(void);
void nc_rsp_i8_close(void);
bool nc_rsp_i8_submit(const int16_t xp[NC_RSP_K],
                    const int16_t wp[NC_RSP_WEIGHTS],
                    uint16_t output[2*NC_RSP_N]);
bool nc_rsp_i8_wait(uint16_t output[2*NC_RSP_N]);
bool nc_rsp_i8_run(const int16_t xp[NC_RSP_K],
                    const int16_t wp[NC_RSP_WEIGHTS],
                    uint16_t output[2*NC_RSP_N]);
#endif
