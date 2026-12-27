/* Include after q8_sd_rsp.inc, without SDOV_RSP_LIVE. Link with
 * q8_sd_rsp_cache.ld and compile with -fno-ipa-icf. Both reducers use
 * the same inputs, result buffer, SP helpers and arithmetic source. */
#ifdef __mips__
static int rsp_consume_alias(const uint8_t *, unsigned, float[RSP_ROWS])
    __attribute__((section(".t64_q8_alias")));
static int rsp_consume_clear(const uint8_t *, unsigned, float[RSP_ROWS])
    __attribute__((section(".t64_q8_clear")));
#endif

#define rsp_consume_live rsp_consume_alias
#define rsp_live_mapped_scale rsp_alias_mapped_scale
#include "q8_sd_rsp_live.inc"
#undef rsp_live_mapped_scale
#undef rsp_consume_live

#define rsp_consume_live rsp_consume_clear
#define rsp_live_mapped_scale rsp_clear_mapped_scale
#include "q8_sd_rsp_live.inc"
#undef rsp_live_mapped_scale
#undef rsp_consume_live
