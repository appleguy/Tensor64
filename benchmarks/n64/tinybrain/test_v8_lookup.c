#include <assert.h>
#include "v8_lookup_generated.h"
int main(void) {
 struct v8_band a,b; uint32_t offset; unsigned lane;
 assert(!v8_lookup(0,V8_GATE,0,0,&a));
 assert(!v8_lookup(0,V8_UP,0,0,&b));
 assert(a.sector!=b.sector && a.format==V8_Q4 && b.format==V8_Q4);
 for(unsigned l=0;l<12;l++) for(unsigned r=V8_GATE;r<=V8_DOWN;r++) for(unsigned e=0;e<24;e++) {
  unsigned rows=r==V8_DOWN?768:512;
  for(unsigned row=0;row<rows;row+=64) {
   assert(!v8_lookup(l,(enum v8_role)r,e,row,&a));
#ifdef TEST_COMBINED
   assert(a.format==V8_Q4);
#endif
  }
 }
 unsigned tokens[]={0,103,104,31928,31999};
 for(unsigned i=0;i<sizeof(tokens)/sizeof(tokens[0]);i++) for(unsigned s=0;s<3;s++) {
  assert(!v8_embedding(tokens[i],s,&a,&offset,&lane));
  assert(offset+v8_embedding_tile_bytes(a.format)<=a.valid_bytes && lane==tokens[i]%8);
 }
#ifdef TEST_COMBINED
 assert(a.format==V8_Q4 && a.rows==72 && a.valid_bytes==31968 && a.padded_bytes==32256);
#else
 assert(a.format==V8_Q6_HALF);
 assert(a.rows==72 && a.valid_bytes==45360 && a.padded_bytes==45568);
#endif
 assert(v8_lookup(0,V8_GATE,24,0,&a));
 assert(v8_lookup(0,V8_GATE,0,1,&a));
 /* Rows beyond bit 11 used to select a different expert's valid packet. */
 assert(!v8_lookup(0,V8_GATE,1,0,&a));
 assert(v8_lookup(0,V8_GATE,0,4096,&b));
 assert(v8_lookup(0,V8_DOWN,1,4096+64,&b));
 assert(!v8_lookup(0,V8_HEAD,0,104*40,&a));
 assert(v8_lookup(0,V8_HEAD,0,31999,&a));
 assert(v8_embedding(32000,0,&a,&offset,&lane));
 for(unsigned l=0;l<12;l++) for(unsigned r=V8_ATTN_NORM;r<=V8_ROUTER;r++) {
  assert(!v8_raw_lookup(l,(enum v8_raw_role)r,&a));
  assert(a.format==V8_RAW_LE && a.valid_bytes==(r==V8_ROUTER?73728u:3072u));
 }
 assert(!v8_raw_lookup(0,V8_OUTPUT_NORM,&a) && a.valid_bytes==3072);
 assert(!v8_raw_lookup(0,V8_METADATA,&a) && a.valid_bytes>65535 && a.cols==0);
 assert(v8_raw_lookup(1,V8_OUTPUT_NORM,&a));
 assert(v8_raw_lookup(12,V8_ROUTER,&a));
 return 0;
}
/* Author · codex-01a2bfbb-732b-7bc3-84a3-044559a411e2 · Codex GPT-6 · trial-dlq.12.45.24 */
