static inline void jf_band(unsigned layer,unsigned expert,unsigned band,
                           unsigned *lba,unsigned *sectors,unsigned *offset)
{
#ifdef T64_JOINT_DESCRIPTION_V8
    struct mrd_transfer packet;
    if (!mrd_lookup(layer,expert,band,&packet)) v8c_retain(&controller,232);
    *lba=packet.lba;
    *sectors=packet.sectors;
    *offset=packet.offset;
#else
    unsigned role=band<16 ? band%2 : 2;
    unsigned row=band<16 ? band/2 : band-16;
    *sectors=role==2 ? mr_map[layer].down : 56;
    *lba=mr_map[layer].lba[role]+(expert*(role==2 ? 12 : 8)+row)*(*sectors);
    *offset=role==2 ? 458752u+row*(*sectors)*512u : band*28672u;
#endif
}

/* Fill adapter */
static bool jf_replacement(unsigned expert)
{
    if (!mr_wave.active || rh.phase<2 || expert>=MR_EMPTY)
        return false;
    unsigned local=mr_wave.slot_by_expert[expert];
    return local<mr_wave.count && mr_wave.prior[local]<MR_EMPTY &&
           mr_wave.prior[local]!=expert && mr_wave.next_id[local]==expert;
}

/* Pure destination authority. mr_address independently checks both guards
 * and matches this destination again after the ticket is joined. */
static uint32_t jf_destination(unsigned band)
{
    if (!mr_wave.active || mr_wave.next>=mr_wave.limit || band>=MR_BANDS ||
        band!=mr_wave.next%MR_BANDS || !band || band==16)
        return 0;
    unsigned expert=mr_wave.batch[mr_wave.next/MR_BANDS];
    if (!jf_replacement(expert)) return 0;
    unsigned local=mr_wave.slot_by_expert[expert], slot=mr_wave.slot+local;
    if (slot>=MR_COUNT || mr_ready[slot]!=MR_EMPTY ||
        mr_wave.joined[local]!=((1u<<band)-1))
        return 0;
#ifdef T64_JOINT_DESCRIPTION_V8
    struct mrd_transfer packet;
    unsigned source;
    return mrd_lookup(mr_wave.layer,expert,band,&packet) && mr_slot_source(slot,&packet,&source)
         ? source : 0;
#else
    unsigned lba,sectors,offset;
    jf_band(mr_wave.layer,expert,band,&lba,&sectors,&offset);
    if (offset+sectors*512u>mr_size[slot]) return 0;
    return mr_base[slot]+offset;
#endif
}

static inline uint32_t v8c_ahead_slot_key(struct v8_image_c *c,uint32_t lba,
                                         uint32_t sectors,uint32_t source)
{
    if (c!=&controller || !MR_SP_JOINED || v8c_hp_pending() ||
        (owner!=5 && owner!=7) || !source)
        return 0;
    unsigned band=mr_wave.next%MR_BANDS;
    if (source!=jf_destination(band) || owner!=(band<16 ? 5u : 7u)) return 0;
    unsigned expert=mr_wave.batch[mr_wave.next/MR_BANDS], actual,count,offset;
    jf_band(mr_wave.layer,expert,band,&actual,&count,&offset);
    if (lba!=actual || sectors!=count) return 0;
    return (rh.phase<<24)|(mr_wave.layer<<16)|(expert<<8)|band;
}

/* Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79 */
