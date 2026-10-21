/* Evidence for README "Tools tried": CBMC 6.11.0 refuses pointer-based shared access in concurrent programs under its default checks
 * ("pointer handling for concurrency is unsound"), and with --no-standard-checks the same header code produced an impossible
 * trace (hw_busy=1 with no writer). Reproduce on the first (pointer-based) harness shape: any program that threads a pointer
 * to a shared global through an inline function, e.g.: cbmc cbmc_pointer_concurrency.c */
#include <pthread.h>
#include <assert.h>
typedef struct { volatile unsigned a,b; } S;
S G;
static inline int rd(const S*s){ return s->a; }
void *t(void*x){ __CPROVER_atomic_begin(); G.a=1; G.b=1; __CPROVER_atomic_end(); return 0; }
int main(){ pthread_t th; pthread_create(&th,0,t,0); unsigned x=rd(&G); unsigned y=G.b; assert(!(x==0&&y==1)); return 0; }
