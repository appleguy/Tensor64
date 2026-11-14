import subprocess
import re
import tempfile
import unittest
from pathlib import Path
import stage_hooks

HERE = Path(__file__).resolve().parent
RECOVERED = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-19-2-recovered-fixtures-20261113')

class Bridge(unittest.TestCase):
    def test_real_chain_in_both_contexts(self):
        for arm in ('off', 'on'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
                source = RECOVERED / ('build-'+arm) / 'g5l2/source/benchmarks/n64/e2e_decoder_v1'
                out = Path(d)
                (out/'x5v6_chain.h').write_text(stage_hooks.transform((source/'x5v6_chain.h').read_text()))
                (out/'x5v6_ring_sched.h').write_bytes((source/'x5v6_ring_sched.h').read_bytes())
                split = int(arm == 'on')
                code = '''#include <stdint.h>
#include <assert.h>
static void observe(unsigned, unsigned, unsigned);
#define W7_CHAIN_TRACE_EDGES 1
#define L9_CHAIN_HOOK(e,k,d) observe(e,k,d)
#include "x5v6_chain.h"
''' + ('#define L9_SPLIT_CHAIN 1\n' if split else '') + '''#include "chain_bridge.h"
static l9_probe p;
static unsigned ctx;
static void observe(unsigned e,unsigned k,unsigned d) { (void)d; assert(l9_chain_event(&p,ctx,SPLIT,L9_STAMP,e,k,123,5,6,7)); }
static bool start(void *h,uint64_t k) { (void)h;(void)k;return true; }
static bool busy(void *h) { (void)h;return false; }
static void done(void *h,uint64_t k) { (void)h;(void)k; }
int main(void) {
 w7_chain c; w7_chain_hw h={0}; h.dma_start=start; h.dma_busy=busy; h.dma_done=done; h.dma_second=start;
 w7_chain_init(&c,2550); c.next_load=1430;
 for (unsigned i=0;i<RING_SLOTS;i++) c.ring.finished[i]=2000;
 for (unsigned i=0;i<sizeof c.ring.shared_finished/sizeof c.ring.shared_finished[0];i++) c.ring.shared_finished[i]=2000;
''' + (''' for (unsigned i=0;i<RING_SLOTS;i++) c.ring.front_finished[i]=2000;
''' if split else '') + ''' w7_chain_poll(&c,&h);
 assert(p.main.used==2 && (p.main.records[0].token_key>>10)==16 && (p.main.records[0].token_key&1023u)==l9_key(0,SPLIT?L9_Q:L9_SHARED,L9_ELIGIBLE));
 ctx=1;
''' + (''' h.dma_tail=start;
 w7_chain_isr(&c,&h); assert(p.irq.used==3 && (p.irq.records[0].token_key&1023u)==l9_key(0,L9_Q,L9_DONE));
 assert((p.irq.records[1].token_key&1023u)==l9_key(0,L9_T,L9_ELIGIBLE));
 w7_chain_isr(&c,&h); assert((p.irq.records[3].token_key&1023u)==l9_key(0,L9_T,L9_DONE));
''' if split else ''' w7_chain_isr(&c,&h); assert(p.irq.used==3 && (p.irq.records[0].token_key&1023u)==l9_key(0,L9_SHARED,L9_DONE));
''') + ''' return 0;
}
'''
                (out/'test.c').write_text(re.sub(r'\bSPLIT\b', str(split), code))
                subprocess.run(['cc','-std=c99','-Wall','-Wextra','-Werror','-DG3_RING_REGIONS','-DX5V6_G=5','-I',str(HERE),'-I',d,str(out/'test.c'),'-o',str(out/'test')],check=True)
                subprocess.run([str(out/'test')],check=True)

if __name__ == '__main__': unittest.main()
