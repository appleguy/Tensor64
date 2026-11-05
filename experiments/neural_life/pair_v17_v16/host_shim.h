#ifndef PAIR_HOST_SHIM_H
#define PAIR_HOST_SHIM_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef struct { void *buffer; int stride; } surface_t;
static uint32_t pair_host_ms;
#define TICKS_READ() ((uint32_t)((uint64_t)pair_host_ms*46875u))
#define UncachedAddr(p) (p)
#define debugf printf
static inline void data_cache_hit_writeback(const void *p,size_t n){(void)p;(void)n;}
#endif
