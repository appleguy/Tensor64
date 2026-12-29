/* Resident attention shares the joined head landings. The role is known
 * before the matrix; the action table supplies all PI order and slots. */
static const volatile unsigned jva_early=JVA_EARLY;
static unsigned jva_role;
extern bool jva_manifest(unsigned,unsigned,unsigned,unsigned *,unsigned *);
static struct {
    struct jv_counts traffic;
    unsigned matrices, bytes, wait, span;
} jva_counts[5];

static bool jva_key(const struct jg_action *a,unsigned *lba,unsigned *sectors,
                    unsigned *source)
{
    bool hot;
    if (owner!=3 || !jva_manifest(jv.layer,jva_role,a->request,lba,sectors))
        return false;
    *lba+=V8C_PACKED_FIRST;
    return rq_address(*lba,*sectors,source,&hot)==2 && hot;
}

static void jva_publish(unsigned bytes)
{
    ++rq.visited;
    ++rq.hits;
    rq.hit_bytes+=bytes;
    jva_counts[rh.phase].bytes+=bytes;
    jva_counts[rh.phase].wait+=v8c_hp.wait;
    jva_counts[rh.phase].span+=v8c_hp.span;
}
