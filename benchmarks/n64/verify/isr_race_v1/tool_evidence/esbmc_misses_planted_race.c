/* Evidence for README "Tools tried": ESBMC 8.6.0 (brew) reports VERIFICATION SUCCESSFUL on this program although the race exists
 * (production-header w7_chain_may_issue + the v2 predicate order; env thread completes load 0 and runs the ISR between the reads).
 * ESBMC switches contexts between statements, not between the operands of one && chain, and did not find it here.
 * Reproduce: esbmc esbmc_misses_planted_race.c -DUSE_ESBMC -I ../../w7_overlap_v1 --unwind 5 --no-unwinding-assertions --quiet */
#include <pthread.h>
#include <assert.h>
#include "w7_chain.h"
static w7_chain C; static w7_chain_hw H; static volatile int busy, irq;
static bool st_(void*h,uint64_t k){ if(busy) return false; busy=1; return true; }
static bool bz(void*h){ return busy!=0; }
static void dn(void*h,uint64_t k){}
static bool stalled_old(const w7_chain *c, uint32_t k) { return c->finalized <= k && !c->pending && !w7_chain_may_issue(c); }
void *env(void*a){ __ESBMC_atomic_begin(); busy=0; irq=1; __ESBMC_atomic_end(); __ESBMC_atomic_begin(); if(irq){ irq=0; w7_chain_isr(&C,&H);} __ESBMC_atomic_end(); return 0; }
int main(){ H.dma_start=st_; H.dma_busy=bz; H.dma_done=dn; w7_chain_init(&C,1);
  w7_chain_poll(&C,&H); /* issues load 0 */
  pthread_t t; pthread_create(&t,0,env,0);
  bool st = stalled_old(&C,0);
  assert(!st);
  return 0; }
