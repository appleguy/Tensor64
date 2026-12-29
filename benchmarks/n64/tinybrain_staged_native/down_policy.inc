/* Local bypass down ordinals. Validate the live descriptor before posting. */
enum { DOWN_COUNT = 12 };
static inline unsigned down_next(unsigned ordinal)
{
    static const unsigned char next[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    return ordinal < DOWN_COUNT ? next[ordinal] : DOWN_COUNT;
}
static inline unsigned down_sectors(unsigned layer)
{
    static const unsigned char sectors[] = {53, 37, 37, 53, 37, 37, 53, 37, 37, 53, 53, 53};
    return layer < 12u ? sectors[layer] : 0u;
}
static inline unsigned down_valid(unsigned layer)
{
    static const unsigned short valid[] = {26880, 18944, 18944, 26880, 18944, 18944, 26880, 18944, 18944, 26880, 26880, 26880};
    return layer < 12u ? valid[layer] : 0u;
}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
