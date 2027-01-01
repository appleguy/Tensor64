#ifndef TENSOR64_TINYBRAIN_SD_READER_H
#define TENSOR64_TINYBRAIN_SD_READER_H

#include <stddef.h>
#include <stdint.h>

int tb_sd_open(const char *path, uint32_t expected_bytes);
int tb_sd_read_at(uint32_t offset, void *dst, size_t size);
#ifdef TB_MODEL_RSP_Q8_PIECES
/* Caller owns the aligned range and has invalidated it before its first DMA. */
int tb_sd_read_rsp_at(uint32_t offset, void *dst, size_t size);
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
