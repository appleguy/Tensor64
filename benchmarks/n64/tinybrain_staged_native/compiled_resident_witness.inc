/* Fixed answer bound: prefill plus at most three decode phases. The evidence
 * buffer is observational. Only lr_slots and current demand feed selection. */
enum { CR_PHASES=4, CR_FILL=1, CR_HIT=2, CR_REPLACE=3 };
static struct cr_record {
    uint32_t prior_lba, lba;
    uint8_t prior, expert, action, fan[24];
} cr_records[CR_PHASES][LR_LAYERS];

static bool cr_observe(unsigned phase, unsigned layer, const struct lr_slot *prior,
                       const unsigned fan[24], unsigned expert, uint32_t lba)
{
    if (!phase || phase>CR_PHASES) return false;
    struct cr_record *r=&cr_records[phase-1][layer];
    if (r->lba) return false;
    r->prior=prior->ready ? prior->expert : 24;
    r->prior_lba=prior->ready ? prior->lba : 0;
    r->expert=expert;
    r->lba=lba;
    for (unsigned i=0;i<24;++i) r->fan[i]=fan[i];
    return true;
}

static void cr_commit(unsigned phase, unsigned layer, bool hit)
{
    struct cr_record *r=&cr_records[phase-1][layer];
    r->action=hit ? CR_HIT : r->prior==24 ? CR_FILL : CR_REPLACE;
}

static void cr_report(unsigned phases)
{
    static const char digits[]="0123456789abcdefghijklmnopqrstuvw";
    for (unsigned i=0;i<phases;++i) {
        for (unsigned l=0;l<LR_LAYERS;++l) {
            const struct cr_record *r=&cr_records[i][l];
            if (!r->action) continue;
            char fan[25];
            for (unsigned e=0;e<24;++e) fan[e]=digits[r->fan[e]];
            fan[24]='\0';
            debugf("TBLJ,WAVE,i=%u,l=%u,old=%u,old_lba=%u,e=%u,lba=%u,a=%u,fan=%s\n",
                   i+1,l,(unsigned)r->prior,(unsigned)r->prior_lba,
                   (unsigned)r->expert,(unsigned)r->lba,
                   (unsigned)r->action,fan);
        }
    }
}

/* Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79 */
