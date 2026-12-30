
_Static_assert(2 * JPD_STRIP_ACTIVATION_BYTES == JPD_STRIP_WEIGHT_ADDR,
               "Q6D needs two complete activation slots below the first weight");

bool tb_pk_q6d_step(struct tb_q6d_run *run, struct tb_pk_sp *sp,
                    const struct tb_pk_input *input, const void *packet,
                    size_t bytes, unsigned rows, float *out,
                    uint32_t generation, uint32_t epoch,
                    unsigned fanout, unsigned band)
{
    if (!run) return false;
    bool warm = run->owner != NULL;
    if (run->revoked || !sp || sp->failed || fanout != 1 ||
        band >= 12 || band != run->next) goto reject;
    if (warm) {
        if (sp != run->owner || sp->loaded != CODE_STRIP ||
            epoch != run->epoch || generation != run->generation ||
            input != run->input) goto reject;
    } else {
        if (sp->loaded || generation <= run->generation || epoch <= run->epoch)
            return false;
        run->owner = sp;
        run->input = input;
        run->generation = generation;
        run->epoch = epoch;
    }
    if (!q6d_resident_band(warm, sp, input, packet, bytes, rows, out))
        goto reject;
    ++run->next;
    return true;

reject:
    tb_pk_q6d_revoke(run);
    return false;
}
