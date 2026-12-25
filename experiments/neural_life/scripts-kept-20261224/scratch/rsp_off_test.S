#include <rsp_queue.inc>
.set noreorder
.set at
.text
foo:
  lqv $v04,0,-146,t2
  lqv $v04,0,2,t2
  lqv $v04,0,0,t2
  lrv $v04,0,16,t2
  lrv $v04,0,-16,t2
  lqv $v04,0,-146(t2)
