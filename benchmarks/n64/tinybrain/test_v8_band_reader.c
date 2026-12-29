#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "v8_band_reader.h"
static unsigned calls, fail;
static int read_at(uint32_t off, void *dst, size_t len) {
 ++calls; assert(off==1536 && len==1024); memset(dst,0x5a,len); return fail ? -1 : 0;
}
int main(void) {
 _Alignas(16) uint8_t buf[1024]; const void *p;
 struct v8_band b={2,16,768,64,1000,1024,V8_Q4};
 assert(!v8_read_band(read_at,512,4096,&b,buf,sizeof(buf),&p));
 assert(p==buf+16 && *(const uint8_t *)p==0x5a && calls==1);
 fail=1; assert(v8_read_band(read_at,512,4096,&b,buf,sizeof(buf),&p) && !p); fail=0;
 unsigned before=calls;
 assert(v8_read_band(read_at,1,4096,&b,buf,sizeof(buf),&p));
 assert(v8_read_band(read_at,512,1024,&b,buf,sizeof(buf),&p));
 assert(v8_read_band(read_at,512,4096,&b,buf+1,sizeof(buf)-1,&p));
 assert(v8_read_band(read_at,512,4096,&b,buf,1023,&p));
 assert(v8_read_band(read_at,0xfffffe00u,4096,&b,buf,sizeof(buf),&p));
 b.valid_bytes=1009; assert(v8_read_band(read_at,512,4096,&b,buf,sizeof(buf),&p));
 b.valid_bytes=1000; b.sector=UINT32_MAX; assert(v8_read_band(read_at,512,4096,&b,buf,sizeof(buf),&p));
 assert(calls==before && !p);
 struct v8_band actual; uint32_t tile; unsigned lane;
 assert(!v8_lookup(0,V8_GATE,0,0,&actual));
 assert(!v8_raw_lookup(0,V8_ROUTER,&actual));
 assert(!v8_embedding(31999,2,&actual,&tile,&lane));
 return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
