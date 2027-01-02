#ifndef T64_RSPL_LAUNCH_H
#define T64_RSPL_LAUNCH_H

/* Synchronous IMEM/DMEM uploads; start() launches asynchronously.
   Caller handles cache coherence, physical RDRAM addresses and wait. */
struct t64_rsp_launch {
    void (*code)(const void *, unsigned, unsigned);
    void (*data)(const void *, unsigned, unsigned);
    void (*start)(void);
};

#endif
