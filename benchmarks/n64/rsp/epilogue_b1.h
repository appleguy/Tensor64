#ifndef TENSOR64_EPILOGUE_B1_H
#define TENSOR64_EPILOGUE_B1_H

#if defined(N64) || defined(__N64__)
#include <libdragon.h>
#endif
#include <stdint.h>

void epilogue_b1_init(void);

/* Submit EpilogueB1Cmd_Run command to rspq */
void epilogue_b1_submit(const void *dots_rdram, const void *meta_rdram,
                        const void *gsum_rdram, void *out_rdram,
                        uint32_t rows, uint32_t groups);

#endif
