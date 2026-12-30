/* Post-Q6D lowering. These bits are service ordinals in mr_wave.batch,
 * not expert IDs, routing ranks or the read-ahead cursor. No observer. */
static const volatile uint8_t q6hc_masks[] = { Q6HC_MASKS };
static struct tb_q6d_run q6hc_run;
static uint32_t q6hc_generation, q6hc_grant;
static struct tb_pk_sp *q6hc_sp;
const struct tb_pk_input *q6hc_input;
unsigned q6hc_row;

/* Exactly after successful HALF preparation. The matrix owns the inputs
 * until its wrapped drain. No additional model, profile or transport work. */
bool q6hc_prepared(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                   unsigned layer, unsigned expert, unsigned count, unsigned first)
{
    if (q6hc_input || q6hc_run.owner || sp->failed || first>=count) return false;
    if (count-first > UINT32_MAX-q6hc_generation)
        q6hc_generation=UINT32_MAX;
    else
        q6hc_generation+=count-first;
    if (rh.phase<=1 || count!=1 || first || layer>=sizeof q6hc_masks ||
        !mr_wave.active || mr_wave.layer!=layer || mr_wave.limit!=4u*MR_BANDS ||
        sp->loaded || q6hc_generation==UINT32_MAX || q6hc_grant==UINT32_MAX)
        return true;
    unsigned mask=q6hc_masks[layer];
    if (!mask) return true;
    unsigned i=0;
    while (i<4 && mr_wave.batch[i]!=expert) ++i;
    if (i==4 || !(mask & (1u<<i))) return true;
    if (!MR_SP_JOINED) return false;
    ++q6hc_grant;
    q6hc_sp=sp;
    q6hc_input=input;
    return true;
}

static bool q6hc_project(struct tb_pk_sp *sp, const struct tb_pk_input *input,
                         const void *packet, size_t bytes, unsigned rows, float *out)
{
    if (!q6hc_input)
        return tb_pk_project_q6_down(sp,input,packet,bytes,rows,out);
    if (q6hc_sp!=sp || q6hc_input!=input || q6hc_row%64u || q6hc_row>=768u)
        return false;
    return tb_pk_q6d_step(&q6hc_run,sp,input,packet,bytes,rows,out,
                          q6hc_generation,q6hc_grant,1,q6hc_row/64u);
}

bool q6hc_close(struct tb_pk_sp *sp, bool success, bool (*drain)(struct tb_pk_sp *))
{
    if (q6hc_input && q6hc_sp!=sp) return false;
    bool complete=!q6hc_input || (q6hc_run.owner==sp && !q6hc_run.revoked &&
                                   q6hc_run.next==12);
    bool joined=q6hc_run.owner ? tb_pk_q6d_finish(&q6hc_run,drain) : drain(sp);
    if (!joined) {
        sp->failed=true;
        return false;
    }
    q6hc_input=NULL;
    q6hc_sp=NULL;
    return success && complete && !sp->failed;
}

/* rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1 */
