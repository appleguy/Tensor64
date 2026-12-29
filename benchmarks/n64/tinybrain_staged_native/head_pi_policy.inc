/* Only for a complete acknowledged resident head. */
enum { HP_COUNT = 308 };
static inline unsigned hp_next(unsigned i)
{
    return i < HP_COUNT ? (i + 1u) : HP_COUNT;
}
static inline unsigned hp_slot(unsigned i)
{
    return i < HP_COUNT ? (i & 1u) : 0u;
}
static inline unsigned hp_sectors(unsigned i)
{
    return i < HP_COUNT ? (i == HP_COUNT-1u ? 89u : 128u) : 0u;
}
static inline unsigned hp_valid(unsigned i)
{
    return i < HP_COUNT ? (i == HP_COUNT-1u ? 45360u : 65520u) : 0u;
}
static inline unsigned hp_cart(unsigned i)
{
    return i < HP_COUNT ? (0x10800800u + i * 65536u) : 0u;
}
static inline unsigned hp_lba(unsigned i)
{
    return i < HP_COUNT ? (16137953u + i * 128u) : 0u;
}
static inline unsigned hp_first(unsigned i)
{
    return i < HP_COUNT ? (i * 104u) : 0u;
}
static inline unsigned hp_row(unsigned i)
{
    return i < HP_COUNT ? (i * 104u) : 0u;
}
static inline unsigned hp_rows(unsigned i)
{
    return i < HP_COUNT ? (i == HP_COUNT-1u ? 72u : 104u) : 0u;
}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
