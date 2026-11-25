#ifndef PEBBLE_HOST_MALLOC_H
#define PEBBLE_HOST_MALLOC_H
/* macOS has no <malloc.h>; the guest's 16-byte-aligned allocator lives here. */
#include <stddef.h>
void *memalign(size_t alignment, size_t size);
#endif
