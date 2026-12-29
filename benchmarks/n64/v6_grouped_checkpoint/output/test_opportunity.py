"""Run the actual PI policy with fake status and no device or clock."""
import subprocess
from emit import HERE, MAC, base, compose

PRELUDE = r"""
#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
enum { O0=20 };
typedef struct { unsigned band; } cut;
static const cut cuts[]={{O0+2},{O0+3},{O0+3},{O0+4}};
typedef struct { unsigned checked,hit,paid_hit,paid_busy; } probe_log;
typedef struct { bool diagnostic; signed char owner[4]; probe_log probes[2]; } run_state;
typedef struct { unsigned piece; bool busy; unsigned active; } output_pipe;
static unsigned now, raw, closed, issued;
#define PI_STATUS (&raw)
static unsigned count(void) { return ++now; }
static void fail(const char *why) { (void)why; abort(); }
static unsigned open_piece(run_state *r, unsigned i, bool timed) {
    assert(timed && i==++issued);
    unsigned b=cuts[i].band;
    r->owner[(b-O0)%4]=b;
    return i;
}
static void close_piece(run_state *r, unsigned part, bool sampled, unsigned status, unsigned lo) {
    assert(r->diagnostic && sampled && status==8 && lo && part==closed++);
}
"""

TEST = r"""
int main(void) {
    run_state r={.diagnostic=true, .owner={20,21,22,-1}};
    output_pipe p={.piece=1,.busy=true};
    raw=1;
    opportunity(&r,&p,0,0);
    assert(!closed && !issued && p.busy && r.probes[0].paid_busy);
    raw=8;
    opportunity(&r,&p,0,1);  /* O2 joins, O3 begins */
    opportunity(&r,&p,0,2);  /* O3 continuation, same slot */
    opportunity(&r,&p,0,3);  /* O0 still held, O4 blocked */
    assert(closed==2 && issued==2 && p.busy && p.piece==3 && r.owner[0]==20);
    assert(r.probes[0].checked==7 && r.probes[0].hit==6 && r.probes[0].paid_hit);
    r.owner[0]=-1;
    opportunity(&r,&p,1,0);
    assert(closed==3 && issued==3 && r.owner[0]==24 && r.probes[1].hit==1);
    opportunity(&r,&p,1,1);  /* no successor */
    assert(r.probes[1].checked==1 && p.busy);
    return 0;
}
"""

if __name__ == "__main__":
    functions = base.window(compose("guest"), "static __attribute__((noinline,noclone)) void next_output(",
                            "static void checked_body(")
    code = PRELUDE + functions.replace("noinline,noclone", "noinline") + TEST
    subprocess.run(["fleet-ssh", "-C", f"/Volumes/NVM/T64-build/{MAC}", "mac.local",
                    "export TMPDIR=$PWD/obj; cc -std=c11 -Wall -Wextra -Werror -O2 "
                    "-x c - -o obj/op_test && obj/op_test && rm obj/op_test"],
                   input=code, text=True, check=True)
    print("PASS busy, idle+IRQ, same-band continuation, live-slot veto, release, final piece")
