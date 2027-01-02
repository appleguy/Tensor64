#ifndef TENSOR64_TINYBRAIN_SD_READER_H
#define TENSOR64_TINYBRAIN_SD_READER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

int tb_sd_open(const char *path, uint32_t expected_bytes);
int tb_sd_read_at(uint32_t offset, void *dst, size_t size);
#ifdef TB_Q8_REQUIRED_TIMING
void tb_sd_required_block(bool waiting);
void tb_sd_required_report(unsigned token);
#endif
#ifdef TB_Q8_SCAN_COMPACT
void tb_sd_compact_begin(void);
void tb_sd_compact_start(void *dst, uint32_t cart, unsigned bytes);
void tb_sd_compact_join(void);
void tb_sd_compact_end(void);
#endif
#ifdef TB_MODEL_RSP_Q8_PIECES
/* Caller owns the aligned range and has invalidated it before its first DMA. */
int tb_sd_read_rsp_at(uint32_t offset, void *dst, size_t size);
#ifdef TB_Q8_PIPELINE
/* Single synchronous reader, one pending CPU job. The caller runs any job
 * left over after a resident or already-landed read. */
void tb_sd_set_pi_work(void (*work)(void *), void *context);
void tb_sd_run_pi_work(void);
#ifdef TB_Q8_LANDINGS
#ifdef TB_Q8_COMPACT_LANDINGS
#include TB_MODEL_CONFIG
enum {
    TB_Q8_LANDING_COLS = TB_D > TB_HIDDEN ? TB_D : TB_HIDDEN,
    TB_Q8_LANDING_BYTES = ((TB_Q8_LANDING_COLS + 127) / 128) * 8704,
    TB_Q8_SCAN_LANDING_BYTES = 69632,
    TB_Q8_SCAN_LANDINGS = TB_Q8_LANDINGS * TB_Q8_LANDING_BYTES / TB_Q8_SCAN_LANDING_BYTES,
};
void *tb_sd_scan_landing(unsigned index);
#else
enum { TB_Q8_LANDING_BYTES = 69632 };
#define TB_Q8_SCAN_LANDING_BYTES TB_Q8_LANDING_BYTES
#define TB_Q8_SCAN_LANDINGS TB_Q8_LANDINGS
#define tb_sd_scan_landing tb_sd_landing
#endif
void *tb_sd_landing(unsigned index);
#endif
#endif
#ifdef TB_MODEL_KEEP_260
enum { TB_SD_PIECE_SECTORS = 205 };
bool tb_sd_keeps_sector(uint32_t offset);
#ifdef TB_MODEL_SD_AHEAD_260
struct tb_sd_span {
    uint32_t offset, bytes;
};
void tb_sd_ahead_begin(const struct tb_sd_span *spans, unsigned count);
void tb_sd_ahead_end(bool complete);
#ifdef TB_Q8_PIPELINE
/* A cold kept span can be filled by the ahead queue directly into its
 * final cartridge allocation; subsequent reads use the existing kept path. */
bool tb_sd_ahead_begin_cold_kept(const struct tb_sd_span *spans, unsigned count, unsigned page_sectors, bool allow_partial);
#endif
#ifdef TB_GATE_UP_PREFETCH
/* 1 landed, 0 would wait for card, -1 read error. */
#ifdef TB_Q8_LANDINGS
/* A completed prefix may be shorter than size at a card-page boundary. */
int tb_sd_ahead_try_read_prefix(uint32_t offset, void *dst, size_t size);
#ifdef TB_Q8_ASYNC_EXTRAS
/* At most one staged PI DMA. Collect before reusing its destination or
 * making a synchronous PI request. */
int tb_sd_ahead_start_prefix(uint32_t offset, void *dst, size_t size);
#ifdef TB_Q8_PI_CHAIN
/* Land a completed cartridge prefix across consecutive matrix slots. */
int tb_sd_ahead_start_chain(uint32_t offset, size_t block, unsigned blocks);
#ifdef TB_Q8_MATRIX_CHAIN
struct tb_sd_ready_span {
    uint32_t offset;
    unsigned block_bytes, blocks, landing;
};
int tb_sd_ahead_start_chain_at(uint32_t offset, size_t block, unsigned blocks, unsigned landing);
#ifdef TB_Q8_CROSS_CHAIN
int tb_sd_ahead_start_ready(const struct tb_sd_ready_span *spans, unsigned count);
void tb_sd_matrix_landing_set(unsigned base);
void *tb_sd_matrix_landing(unsigned block);
#endif
bool tb_sd_ahead_chain_ready(unsigned bytes, bool wait);
#endif
#endif
bool tb_sd_ahead_collect(bool wait);
#endif
#endif
int tb_sd_ahead_try_read_rsp(uint32_t offset, void *dst, size_t size);
#endif
#endif
#else
enum { TB_SD_PIECE_SECTORS = 128 };
#endif
#endif
const char *tb_sd_error(void);
void tb_sd_close(void);
#ifdef TB_MODEL_CONFIG
unsigned tb_sd_pi_handoff_resets(void);
void tb_sd_begin_token(unsigned index);
#ifdef TB_MODEL_SD_LIST
void tb_sd_end_token(void);
#endif
void tb_sd_log_io(void);
#endif

#endif
