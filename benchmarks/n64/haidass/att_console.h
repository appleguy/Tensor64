/* attention8.S for haidass_fixed.c: started when the 4-bit bands are done, and
 * finished before the next ones start. */
extern const uint8_t att8_code[], att8_end[];
enum { CODE_ATT8 = 98 };
static bool att_start(const int16_t *operand, unsigned operand_stride, const int8_t *cache, unsigned tiles, unsigned depth,
                      unsigned tile_stride, unsigned head_stride, uint16_t *out);
static bool att_join(void);
#define HD_ATT_FLUSH(data, bytes) data_cache_hit_writeback(data, bytes)
#define HD_ATT_START att_start
#define HD_ATT_JOIN att_join
