/* Appended only to the pinned native guest translation unit. */
#if !defined(TB_NATIVE_DIRECT) || !defined(TB_V8) || defined(TB_PACKED_GATE) || defined(TB_PACKED_EXECUTOR) || defined(TB_HEAD_CACHE) || defined(TB_PROJECT_AHEAD)
#error TBND requires the synchronous native core
#endif
_Static_assert(__alignof__(buffer)>=64 && sizeof buffer==0x19a00,"native landing");
void *tbnd_buffer(size_t *bytes)
{
    *bytes=sizeof buffer;
    return buffer;
}
/* Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24 */
