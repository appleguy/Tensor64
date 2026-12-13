/* Same signed, exact folded activation as the L1 W4 product probe.
 * For G18 keep the same activation scale for all 1152 inputs. Only sum
 * already shifted Q6 integers, cast once after the last partial. */
DEFINE_RSP_UCODE(rsp_l1w4);
typedef struct {
    struct {uint32_t pair[32]; uint16_t rem[32];} g[8];
    struct {int16_t hi,lo;} bias[8];
} l1_operand;
_Static_assert(sizeof(l1_operand)==1568,"W4 ACT");
static _Alignas(16) l1_operand operand;
static _Alignas(16) uint16_t result[4096];
static _Alignas(16) uint32_t args[8];
#define PUBLISHED SP_DMEM[0xf10 / 4]
static uint32_t sp_ticks,sp_bytes,sp_calls,groups18_ticks;

static void prepare(const int16_t *a,unsigned groups) {
    L1_BEGIN(PREPARE);
    for (unsigned g=0;g<groups;g++) {
        int sum=0;
        for (unsigned j=0;j<32;j++) {
            int l=*a++,r=*a++;
            operand.g[g].pair[j]=((uint32_t)l<<16)|(uint16_t)((r>>4)-l);
            operand.g[g].rem[j]=(uint16_t)((r&15)<<12);
            sum+=l+r;
        }
        operand.bias[g].hi=(int16_t)((-sum)>>4);
        operand.bias[g].lo=(int16_t)((-sum)&15);
    }
    data_cache_hit_writeback(&operand,sizeof(operand));
    L1_END(PREPARE);
}
static void l1_launch(const uint8_t *p,unsigned groups,unsigned count) {
    args[0]=PhysicalAddr(&operand);
    args[1]=PhysicalAddr(p);
    args[2]=PhysicalAddr(result);
    args[3]=count;
    args[4]=args[5]=args[6]=0;
    args[7]=groups;
    data_cache_hit_writeback(args,sizeof(args));
    uint32_t start=TICKS_READ();
    rsp_load_data(args,sizeof(args),0xf00);
    rsp_run_async();
    while (!(*SP_STATUS&SP_STATUS_HALTED)) REQUIRE(TICKS_READ()-start<46875000u);
    REQUIRE(PUBLISHED==count);
    sp_ticks+=TICKS_READ()-start;
    sp_calls++;
    sp_bytes+=32+1568+count*(groups*1032+128);
    data_cache_hit_invalidate(result,128*count);
}
static inline int32_t l1_join(unsigned i) {
    unsigned j=2*(i&~7u)+(i&7);
    return (int32_t)(((uint32_t)result[j+8]<<16)|result[j]);
}
static void l1_stripes(const uint8_t *p,unsigned groups,unsigned count,unsigned start,
                       const int16_t *act,float factor,float *out,int patch,int prepared) {
    out+=32*start;
    if (groups<=8) {
        /* SP only reads the folded operand in RDRAM. Each launch still
         * reloads DMEM, and every result still gets its own invalidation. */
        if (!L1_REUSE || !prepared) prepare(act,groups);
        l1_launch(p,groups,count);
        for (unsigned i=0;i<count*32;i++) {
            int y=l1_join(i);
            if (patch) y=l1_fix(y,act,start*32+i);
            out[i]=(float)y*factor;
        }
    } else {
        REQUIRE(!patch && groups==18);
        uint32_t t=TICKS_READ();
        for (unsigned r=0;r<count;r++) {
            int64_t sum[32]={0};
            for (unsigned j=0;j<18;j+=8) {
                unsigned k=j==16?2:8;
                prepare(act+64*j,k);
                l1_launch(p+(r*18+j)*1032,k,1);
                for (unsigned i=0;i<32;i++) sum[i]+=l1_join(i);
            }
            for (unsigned i=0;i<32;i++) {
                REQUIRE(sum[i]>=INT32_MIN && sum[i]<=INT32_MAX);
                out[r*32+i]=(float)(int32_t)sum[i]*factor;
            }
        }
        groups18_ticks+=TICKS_READ()-t;
    }
}
