#include "wire.h"
#include <stdio.h>
static l9_probe probe;
static int sink(void *unused, int irq, const l9_record *r) {
    unsigned char out[L9_WIRE_RECORD_BYTES];
    (void)unused; (void)irq;
    l9_wire_record(out, r);
    return fwrite(out, 1, sizeof out, stdout) == sizeof out;
}
int main(int argc, char **argv) {
    (void)argv;
    if (!l9_emit(&probe, 0, 1, L9_STAMP, 16, l9_key(9,L9_Q,L9_DONE), 0xfffffffeu, 5, 6, 7)) return 1;
    if (!l9_emit(&probe, 0, 1, L9_STAMP, 17, l9_key(0,L9_EXPERT,L9_POLL), argc > 1 ? UINT64_C(0x100000001) : 1, 8, 9, 10)) return 1;
    return !l9_export_quiescent(&probe, sink, NULL);
}
