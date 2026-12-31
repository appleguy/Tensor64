/* V8 adapter. The build supplies mrd_role_map and mrd_packet_map from the
 * independently checked model description. All addresses are byte offsets
 * within a lease or sector LBAs in the original packed image. */
#ifndef T64_JOINT_DESCRIPTION_V8
#define T64_JOINT_DESCRIPTION_V8 1

enum { MRD_GATE, MRD_UP, MRD_DOWN };
struct mrd_role {
    uint32_t first_lba;
    uint16_t bands, rows, valid, padded;
    uint16_t expert_step, band_step; /* sectors */
};
struct mrd_packet {
    uint32_t offset;
    uint16_t row;
    uint8_t role, index;
};
struct mrd_transfer {
    uint32_t lba, offset;
    uint16_t sectors, padded, valid, row;
    uint8_t role;
};

/* MRD_TABLES */

static inline bool mrd_lookup(unsigned layer,unsigned expert,unsigned ordinal,
                              struct mrd_transfer *out)
{
    if (layer>=MRD_LAYERS || expert>=MRD_EXPERTS || ordinal>=MRD_PACKETS)
        return false;
    const struct mrd_packet *packet=&mrd_packet_map[layer][ordinal];
    const struct mrd_role *role=&mrd_role_map[layer][packet->role];
    unsigned sectors=role->padded/MRD_SECTOR_BYTES;
    *out=(struct mrd_transfer){
        .lba=role->first_lba+expert*role->expert_step+packet->index*role->band_step,
        .offset=packet->offset,.sectors=sectors,.padded=role->padded,
        .valid=role->valid,.row=packet->row,.role=packet->role,
    };
    return true;
}

static inline bool mrd_matches_image_offset(const struct mrd_transfer *packet,
                                            uint32_t image_offset)
{
    return image_offset % MRD_SECTOR_BYTES == 0 &&
           MRD_IMAGE_LBA + image_offset / MRD_SECTOR_BYTES == packet->lba;
}
#endif
/* Author · packed-lowering · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79 */
