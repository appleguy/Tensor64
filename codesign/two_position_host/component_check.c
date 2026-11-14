/* Off-trajectory component smoke test using actual trained inputs and weights.
 * It is NOT a full decoder or two-position verification result. */
#define main t64_preserved_replay_main
#include "host_engram_replay.c"
#undef main
#include "g3_rank_head.h"

int main(int argc,char **argv) {
    if(argc!=2 || strcmp(argv[1],"--run")) return 2;
    static e_model m; static e_state s;
    if(!g3_host_setup(&m)) return 3;
    float input[E_D], tmp[E_D], rank[G3_HEAD_RANK];
    uint8_t ids0[E_LAYERS],ids1[E_LAYERS]; float gates0[E_LAYERS],gates1[E_LAYERS];
    if(!g3_host_row(NULL,6,input)) return 4; /* last real prompt token */
    if(!g3_trained_route(m.g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,m.g3_router_asset,true,1e-6f,tmp,ids0,gates0) ||
       !g3_trained_route(m.g3_router_asset,E_D,E_LAYERS,X5V6_MOE_E,m.g3_router_asset,true,1e-6f,tmp,ids1,gates1) ||
       memcmp(ids0,ids1,sizeof ids0) || memcmp(gates0,gates1,sizeof gates0)) return 5;
    t64_quant tq={s.quant.act,s.quant.sums,0.0f,E_D};
    if(!t64_quantize_act(input,E_D,&tq)) return 6;
    s.quant.scale=tq.scale;
    if(g3_rank_head(&e_cpu_backend,&s,&m.g3_head_a,&m.g3_head_b,&s.quant,s.q6,rank,s.logits)<0) return 7;
    t64_t75 before, proposed, reference;
    if(!t64_t75_init(&before,E_VOCAB) || !t64_t75_observe(&before,6) || !t64_t75_observe(&before,6)) return 8;
    proposed=before; reference=before;
    unsigned target,again;
    if(!t64_t75_select(&before,s.q6,E_VOCAB,&target) || !t64_t75_select(&before,s.q6,E_VOCAB,&again) || target!=again) return 9;
    if(!t64_t75_observe(&proposed,6)) return 10; /* repeated seen token in rejected branch */
    proposed=before; /* full snapshot restoration; never clear an existing bit */
    if(!t64_t75_observe(&proposed,target) || !t64_t75_observe(&reference,target) || memcmp(&proposed,&reference,sizeof proposed) || !(proposed.seen[0] & (1u<<6))) return 11;
    printf("off_trajectory=1 input_token=6 initial_routes_crc=%08x initial_gates_crc=%08x head_q6_crc=%08x winner=%u repeated_seen_rollback=pass\n",e_crc32(0,ids0,sizeof ids0),e_crc32_be_floats(gates0,E_LAYERS),crc_i32be(s.q6,E_VOCAB),target);
    return 0;
}
