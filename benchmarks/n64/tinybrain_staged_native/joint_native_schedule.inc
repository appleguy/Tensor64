/* Included in the staged-file adapter, after the extent lookup. The
 * transport acknowledges the complete SD/PWD0/restore transaction. */
struct jn_fragment {
    uint32_t offset, valid, lba, sectors, skip;
};
struct jn_read {
    uint32_t offset, bytes, rows;
    const struct jn_fragment *fragments;
    const struct jg_action *actions;
    uint16_t count;
    size_t action_count;
};
struct jn_visit {
    const struct v8_staged_file *file;
    const struct jn_read *plan;
    uint32_t offset;
    uint8_t *out;
    uint32_t lba,sectors;
    uint16_t ticket;
};

static bool jn_resolve(const struct jn_visit *visit, unsigned request,
                       uint32_t *lba, uint32_t *sectors, uint32_t *skip)
{
    const struct jn_fragment *f=visit->plan->fragments+request;
    const struct v8_staged_file *file=visit->file;
    uint32_t offset=visit->offset+f->offset, sector=offset/SECTOR;
    size_t i=find_extent(file,sector);
    if (i==file->extent_count) return false;
    const struct v8_staged_extent *e=file->extents+i;
    uint32_t within=sector-e->file_sector;
    *skip=offset%SECTOR;
    *sectors=sector_count(*skip+f->valid);
    *lba=e->lba+within;
    if (*sectors>e->sectors-within || *sectors>file->max_sectors) return false;
    return visit->plan->rows || (*skip==f->skip && *sectors==f->sectors && *lba==f->lba);
}

static int jn_step(void *context,const struct jg_action *action)
{
    struct jn_visit *visit=context;
    const struct v8_staged_file *file=visit->file;
    const struct jn_fragment *f=visit->plan->fragments+action->request;
    uint32_t lba,sectors,skip;
    switch (action->opcode) {
    case JG_SD_ISSUE:
        if (visit->ticket!=JG_NONE ||
            !jn_resolve(visit,action->request,&lba,&sectors,&skip)) return JG_BAD;
        visit->ticket=action->request;
        visit->lba=lba;
        visit->sectors=sectors;
        return JG_DONE;
    case JG_PI_ISSUE:
        if (visit->ticket!=action->request) return JG_BAD;
        if (file->read_sectors(file->context,visit->lba,visit->sectors,file->scratch))
            return JG_FAULT;
        visit->ticket=JG_NONE;
        return JG_DONE;
    case JG_USE:
        memcpy(visit->out+f->offset,(uint8_t *)file->scratch+
               (visit->offset+f->offset)%SECTOR,f->valid);
        if (file->copied) file->copied(file->context,f->valid);
        return JG_DONE;
    case JG_SD_READY:
    case JG_PI_JOIN_RESTORE:
    case JG_RELEASE:
        /* Only serialized groups are admitted. The compound PI callback
         * does the real SD command, READY, PI, and join with boot restore. */
        return JG_DONE;
    default:
        return JG_BAD;
    }
}

static int jn_execute(const struct v8_staged_file *file,const struct jn_read *plan,
                      uint32_t offset,void *out)
{
    struct jn_visit visit={.file=file,.plan=plan,.offset=offset,.out=out,.ticket=JG_NONE};
    for (unsigned i=0;i<plan->count;++i) {
        uint32_t lba,sectors,skip;
        if (!jn_resolve(&visit,i,&lba,&sectors,&skip)) return JG_BAD;
    }
    struct jg_cursor cursor;
    struct jg_cart cart={0};
    struct jg_ram ram;
    jg_init(&cursor,plan->count,&cart,1,&ram,1);
    return jg_run(&cursor,plan->actions,plan->action_count,jn_step,&visit);
}

/* Author · packed-lowering · Codex GPT-6 · trial-r79.1 */
