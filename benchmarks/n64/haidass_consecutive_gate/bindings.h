/* Layer-zero gate/up in the two schedules of prefix 98. The gate ring
 * and every cart piece come directly from haidass_gate_sweep/sweep.h. */
enum { GROUPS=6, POSITIONS=24, SCRATCH=4981872, PANEL_END=5048432+GROUP_BYTES,
       INGRESS=10, JOINT=CUTS-INGRESS };
static const unsigned block_offset[3]={8,0,16};
static const unsigned bases[GROUPS]={7488240,4287024,4422192,4557360,4692528,4827696};
static unsigned position(unsigned row){return bases[row/4]+PITCH*(row%4);}
static unsigned hpn(unsigned g){return SCRATCH+((g+GROUPS-1)%GROUPS)*13312;}
static unsigned hrp(unsigned g){return SCRATCH+(g/2)*PAIR_BYTES;}
static unsigned step(bool d,unsigned n){return (d&&n<14)?2:1;}

/* This is the first dispatch after group zero has released an input bank.
 * A split read consumes the next opportunity too. The last down fragment
 * starts with M group one in both traces. */
static unsigned launch_at(bool d,unsigned n,unsigned g)
{
    if(n==14)return g==1?28:CUTS;
    if(g==step(d,n))return neighbor[n];
    if(g==2*step(d,n)&&n!=13)return after[n];
    return CUTS;
}

static bool check_plan(void)
{
    if(!valid_sweep() || position(8)!=row_at(0) || position(12)!=row_at(4) ||
       hpn(2)!=panel_at(0) || hpn(3)!=panel_at(1) || hrp(2)!=BOTH ||
       position(23)+SUMS+32+GUARD>SCRATCH-GUARD || position(3)+SUMS+32+GUARD>HIGH ||
       PANEL_END+GUARD>4259568+6*135168 || LIMIT+GUARD>bases[0] ||
       hrp(4)+PAIR_BYTES>PANEL_END)return false;
    for(unsigned i=1;i<GROUPS;i++)if(bases[i]!=LOW+135168*(i-1))return false;
    for(unsigned d=0;d<2;d++){
        unsigned cursor=INGRESS;
        for(unsigned n=0;n<SLABS;n++){
            geometry s=slab(n);
            if(gate_piece[n+1]>cursor)return false;
            for(unsigned g=0;g<GROUPS;g+=step(d,n)){
                unsigned j=launch_at(d,n,g);
                if(j==CUTS)continue;
                if(j!=cursor++)return false;
                const cut *q=pieces+j;
                /* The current slab stays live through the last group. */
                if(q->dest<s.base+payload(&s)&&q->dest+q->bytes>s.base)return false;
            }
        }
        if(cursor!=CUTS)return false;
    }
    return true;
}
/* sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169 */
