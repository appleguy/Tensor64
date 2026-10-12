#ifndef T64_GROUPED_STREAM_PROBE_H
#define T64_GROUPED_STREAM_PROBE_H
#include <stdbool.h>
/* Hardware PI-only representative two-group, three-pass model staging probe.
 * No weights inference or N64 generated token/sec can be inferred.
 */
bool t64_grouped_stream_probe_run(bool memory_expanded);
#endif
