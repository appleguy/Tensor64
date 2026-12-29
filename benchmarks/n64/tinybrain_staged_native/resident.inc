/* Exact contiguous packed head range from the deployment and lookup.
 * A monotonically acquired prefix is sufficient because the reader always
 * scans the whole table in ascending order. The span is immutable on hits. */
enum {
    RH_LBA=V8C_PACKED_FIRST+1505, RH_N=307*128+89, RH_CART=0x10800800u,
    RH_END=RH_CART+512*RH_N
};
_Static_assert(RH_END==0x11b3ba00 && RH_END+4<=0x11b40000,"head allocation");
static struct {
    unsigned phase, filled, visited, hits, fills, hit_bytes, fill_bytes, lo, hi;
} rh;
static int rh_address(uint32_t lba,unsigned n,unsigned *source,bool *hit)
{
    *source=V8C_CART;
    *hit=false;
    if (lba>=RH_LBA+RH_N || (lba<RH_LBA && n<=RH_LBA-lba)) return 0;
    if (lba<RH_LBA || !rh.phase || rh.phase>4 || rh.visited>=308 ||
        lba!=RH_LBA+128*rh.visited || n!=(rh.visited==307 ? 89u : 128u)) return -1;
    *hit=rh.phase>1;
    if (rh.filled!=(*hit ? 308u : rh.visited)) return -1;
    *source=RH_CART+(lba-RH_LBA)*512;
    return 1;
}
static void rh_publish(bool hit,unsigned bytes)
{
    ++rh.visited;
    if (hit) {
        ++rh.hits;
        rh.hit_bytes+=bytes;
    } else {
        ++rh.filled;
        ++rh.fills;
        rh.fill_bytes+=bytes;
    }
}

/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
