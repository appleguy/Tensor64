/* Opt-in RSP-command DP_CLOCK evidence. One 16-byte DMEM record in dead
 * KW0 scratch, DMAOut to a 64-byte-isolated RDRAM mailbox. The CPU drains
 * only sixteen sparse sampled tokens (one K and one V command per sample).
 * No guest USB writes while the PI/RSP pipeline is running.
 */
#ifndef G3_RC_STAMP_H
#define G3_RC_STAMP_H
enum { G3_RC_SAMPLES=16, G3_RC_KINDS=2 };
static uint32_t g3_rc_mailbox[G3_RC_KINDS][16] __attribute__((aligned(64)));
static uint32_t g3_rc_result[G3_RC_SAMPLES][G3_RC_KINDS][4];
static unsigned g3_rc_pos=UINT32_MAX, g3_rc_selected[G3_RC_KINDS];
static uint32_t g3_rc_failures;
static unsigned g3_rc_sample_idx(unsigned pos) {
    if (pos<127u || pos>=255u) return UINT32_MAX;
    unsigned tok=pos-127u;
    return (tok%8u)==0 ? tok/8u : UINT32_MAX;
}
static void g3_rc_begin(unsigned pos) {
    g3_rc_pos=pos; g3_rc_selected[0]=g3_rc_selected[1]=0;
    if (g3_rc_sample_idx(pos)<G3_RC_SAMPLES) {
        memset(g3_rc_mailbox,0,sizeof g3_rc_mailbox);
        kernel_cache_wbi(g3_rc_mailbox,sizeof g3_rc_mailbox);
    }
}
static unsigned g3_rc_arg(unsigned kind, unsigned layer, unsigned head, unsigned half) {
    unsigned sample=g3_rc_sample_idx(g3_rc_pos);
    if (sample>=G3_RC_SAMPLES || kind>=G3_RC_KINDS ||
        layer!=sample%E_LAYERS || head!=(sample/2u)%E_NH ||
        half!=sample%2u || g3_rc_selected[kind]) return 128u;
    g3_rc_selected[kind]=1;
    return (1u<<24) | w7_phys24(g3_rc_mailbox[kind]);
}
static void g3_rc_end(unsigned pos) {
    unsigned sample=g3_rc_sample_idx(pos);
    if (sample>=G3_RC_SAMPLES) return;
    kernel_cache_inv(g3_rc_mailbox,sizeof g3_rc_mailbox);
    for (unsigned kind=0;kind<G3_RC_KINDS;kind++) {
        memcpy(g3_rc_result[sample][kind],g3_rc_mailbox[kind],
               4*sizeof(uint32_t));
        if (!g3_rc_selected[kind]) ++g3_rc_failures;
    }
}
static void g3_rc_dump(void) {
    debugf("T64RSPCMD,META,schema=1,samples=%u,commands_per_sample=2,clock=dp24,"
           "ring_depth=1,ring_record_bytes=16,mailbox_bytes=%u,lost=%u\n",
           (unsigned)G3_RC_SAMPLES,(unsigned)sizeof(g3_rc_mailbox),
           (unsigned)g3_rc_failures);
    for (unsigned sample=0;sample<G3_RC_SAMPLES;sample++)
        for (unsigned kind=0;kind<G3_RC_KINDS;kind++) {
            unsigned tok=sample*8u;
            const uint32_t *r=g3_rc_result[sample][kind];
            unsigned magic=kind ? 0x54364356u : 0x5436434bu;
            unsigned target=(1u<<24)|w7_phys24(g3_rc_mailbox[kind]);
            if (r[0]!=magic || r[1]!=target) {
                debugf("T64RSPCMD,ERROR,tok=%u,kind=%u,reason=missing_or_invalid_record,got=%08x,target=%08x\n",
                       tok,kind,(unsigned)r[0],(unsigned)r[1]);
                continue;
            }
            uint32_t begin=r[2]&0xffffffu,end=r[3]&0xffffffu;
            uint32_t delta=(end-begin)&0xffffffu;
            debugf("T64RSPCMD,SAMPLE,tok=%u,kind=%c,layer=%u,head=%u,half=%u,"
                   "begin=%u,end=%u,delta=%u,clock=dp24,device_exclusive=0\n",
                   tok,kind ? 'V':'K',tok/8u%E_LAYERS,
                   (tok/8u/2u)%E_NH,(tok/8u)%2u,
                   (unsigned)begin,(unsigned)end,(unsigned)delta);
        }
}
#endif
