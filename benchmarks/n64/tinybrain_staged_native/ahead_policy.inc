/* Use only after PI restore on the current admitted scratch miss.
 * Require the next validated scratch miss in the same batch. */
static inline unsigned ahead_next(unsigned ordinal)
{
    static const unsigned char successor[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    return ordinal < 16u ? successor[ordinal] : 16u;
}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
