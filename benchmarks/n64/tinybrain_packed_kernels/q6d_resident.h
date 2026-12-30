#ifndef TB_Q6D_RESIDENT_H
#define TB_Q6D_RESIDENT_H

/* Include after packed_kernels.h. One zero-initialized run per exclusive
 * SP owner. For a single prepared HALF input only, across bands 0..11.
 * The owner advances generation on every prepare (even at the same address)
 * and epoch on every new DMEM grant. Neither may wrap during this lifetime.
 * A grant reserves [0,0x240) continuously, including between band calls.
 * A page tag alone cannot identify a grant. */
struct tb_q6d_run {
    struct tb_pk_sp *owner;
    const struct tb_pk_input *input;
    uint32_t generation, epoch;
    unsigned next;
    bool revoked;
};

/* Choose ordinary Q6D before starting for interleaved inputs. On a rejected
 * call never consume its output or retry mid-run. Finish even after failure.
 * A failed finish retains all live leases. Successful finish releases SP,
 * not a failed result. Keep the original per-packet and output leases. */
bool tb_pk_q6d_step(struct tb_q6d_run *run, struct tb_pk_sp *sp,
                    const struct tb_pk_input *input, const void *packet,
                    size_t bytes, unsigned rows, float *out,
                    uint32_t generation, uint32_t epoch,
                    unsigned fanout, unsigned band);

/* Call before any other writer can acquire DMEM. Do not release the grant
 * on a failed drain. Caller supplies its existing (possibly wrapped) drain. */
static inline void tb_pk_q6d_revoke(struct tb_q6d_run *run)
{
    if (run && run->owner) run->revoked = true;
}

static inline bool tb_pk_q6d_finish(struct tb_q6d_run *run,
                                    bool (*drain)(struct tb_pk_sp *))
{
    if (!run || !run->owner) return false;
    tb_pk_q6d_revoke(run);
    if (!drain || !drain(run->owner)) return false;
    run->owner = NULL;
    run->input = NULL;
    run->next = 0;
    run->revoked = false;
    return true;
}

#endif
