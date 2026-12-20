/* SD wrapper for PWD0 (tensor64-sc64, 12-17). SD init/reads set SC64 config id 1 (ROM write enable) to 4, which makes every PWD0
 * read bad. t64_sd_end() clears it and re-arms fast mode, so callers cannot forget. Use it as the ONLY way out of an SD section.
 * Requires the caller's sc64_cmd/unlock/io_w/arm helpers (same ones as sdfast.c). */
#ifndef T64_SD_FAST_H
#define T64_SD_FAST_H
#define T64_SD_BEGIN() do { slow(); enable_interrupts(); } while (0)
#define T64_SD_END() do { disable_interrupts(); uint32_t _x, _y; sc64_cmd('C', 1, 0, &_x, &_y); arm(2); } while (0)
#endif
