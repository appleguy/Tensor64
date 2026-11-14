/* Controlled callback tests for the same pair controller as the real-bank run. */
#include <stdio.h>
#include <stdlib.h>
#include "pair.h"
typedef struct { unsigned calls, observations, last, winners[2], eos; bool stopped; } fixture;
static unsigned all_steps, all_observations;
static bool stopped(const void *p) { return ((const fixture *)p)->stopped; }
static bool step(void *p,unsigned input,void *out,unsigned *winner) {
    fixture *f=p; (void)input; (void)out; all_steps++;
    if (f->stopped || f->calls>=2) return false;
    *winner=f->winners[f->calls++]; return true;
}
static bool observe(void *p,unsigned id) {
    fixture *f=p; all_observations++; if(f->stopped) return false;
    f->observations++; f->last=id; f->stopped=id==f->eos; return true;
}
static bool test(const char *name,unsigned eos,unsigned first,unsigned second,unsigned d1,unsigned d2,
                 bool a1,bool a2,bool eval,bool stop,unsigned calls,unsigned observations,unsigned last) {
    fixture f={.winners={first,second},.eos=eos}, scratch, saved, before;
    pair_ops ops={sizeof f,stopped,step,observe}; pair_result r;
    all_steps=all_observations=0;
    if (!pair_run(&ops,&f,&scratch,&saved,3,d1,d2,eos,NULL,NULL,&r) ||
        r.accept1!=a1 || r.accept2!=a2 || r.evaluated_second!=eval || r.stopped!=stop ||
        f.calls!=calls || f.observations!=observations || f.last!=last ||
        all_steps!=(eval?2u:1u) || all_observations!=(eval?2u:1u)) return false;
    if(stop) {
        before=f;
        if(!pair_run(&ops,&f,&scratch,&saved,3,d1,d2,eos,NULL,NULL,&r) || !r.stopped || memcmp(&f,&before,sizeof f) || all_steps!=(eval?2u:1u) || all_observations!=(eval?2u:1u)) return false;
    }
    printf("controlled=%s pass\n",name); return true;
}
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    unsigned eos=(unsigned)strtoul(argv[1],NULL,10), a=(eos+1)%16384,b=(eos+2)%16384;
    if(!test("first_eos_accepted",eos,eos,b,eos,b,1,0,0,1,1,1,eos) ||
       !test("first_eos_rejected",eos,eos,b,a,b,0,0,0,1,1,1,eos) ||
       !test("false_first_eos",eos,a,b,eos,b,0,0,0,0,1,1,a) ||
       !test("second_eos_accepted",eos,a,eos,a,eos,1,1,1,1,2,2,eos) ||
       !test("second_eos_rejected",eos,a,eos,a,b,1,0,1,1,2,2,eos) ||
       !test("false_second_eos",eos,a,b,a,eos,1,0,1,0,2,2,b) ||
       !test("rollback_wrong_first",eos,a,b,b,eos,0,0,1,0,1,1,a)) return 1;
    return 0;
}
