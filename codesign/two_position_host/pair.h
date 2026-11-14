/* Serial reference pair controller. Callbacks operate on private snapshots. */
#ifndef T64_HOST_PAIR_H
#define T64_HOST_PAIR_H
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
typedef struct {
    size_t size;
    bool (*stopped)(const void *);
    size_t (*remaining)(const void *);
    bool (*step)(void *, unsigned, void *, unsigned *);
    bool (*observe)(void *, unsigned);
} pair_ops;
typedef struct { unsigned first, second; bool evaluated_second, accept1, accept2, stopped, capacity_limited; } pair_result;
/* state is committed only on success; scratch and saved must be distinct. */
static bool pair_run(const pair_ops *ops, void *state, void *scratch, void *saved,
                     unsigned input, unsigned draft1, unsigned draft2, unsigned eos,
                     void *out0, void *out1, pair_result *r) {
    memset(r, 0, sizeof *r);
    if (ops->stopped(state)) { r->stopped=true; return true; }
    size_t remaining=ops->remaining(state);
    if (!remaining) return false;
    r->capacity_limited=remaining==1;
    memcpy(scratch,state,ops->size);
    if (!ops->step(scratch,input,out0,&r->first)) return false;
    r->accept1 = draft1 == r->first;
    /* Never feed a proposed EOS. Observe it only if it is the real first winner. */
    if (r->capacity_limited || r->first==eos || draft1==eos) {
        if (!ops->observe(scratch,r->first)) return false;
    } else {
        memcpy(saved,scratch,ops->size);
        if (!ops->observe(scratch,draft1) || !ops->step(scratch,draft1,out1,&r->second)) return false;
        r->evaluated_second=true;
        r->accept2=r->accept1 && draft2==r->second;
        if (!r->accept1) {
            memcpy(scratch,saved,ops->size);
            if (!ops->observe(scratch,r->first)) return false;
        } else if (!ops->observe(scratch,r->second)) return false;
    }
    r->stopped=ops->stopped(scratch);
    memcpy(state,scratch,ops->size);
    return true;
}
#endif
