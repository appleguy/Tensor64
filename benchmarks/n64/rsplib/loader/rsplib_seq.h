/* CPU side of the sequencer shell. */
#ifndef RSPLIB_SEQ_H
#define RSPLIB_SEQ_H
#include <stdint.h>

typedef struct {
    const char *name;
    const uint8_t *resident, *blob, *desc;
    const uint32_t *word0;      /* per unit: (page << 16) | entry PC */
    uint32_t resident_bytes, blob_bytes, page_count;
} rsplib_plan_t;

/* One unit call.  arg[0..4] as documented by the unit's driver; arg[0..5]
 * are the same words the rspq command of that unit takes. */
typedef struct {
    uint32_t word0;             /* plan->word0[unit] */
    uint32_t arg[7];
} rsplib_rec_t;

/* Run a list to completion on a halted, otherwise unused RSP (not while rspq
 * is running).  Returns the number of page loads, or -1 if the list did not
 * finish.  `list` must be 8-byte aligned. */
int rsplib_seq_run(const rsplib_plan_t *plan, const rsplib_rec_t *list, uint32_t count);

#endif
