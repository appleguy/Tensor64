static inline void kernel_cache_wb(const void *p, size_t n) {
    x5t(EV_CACHE_BEG, 1);
    uint32_t t = TICKS_READ(); data_cache_hit_writeback((void *)p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
    x5t(EV_CACHE_END, 1);
}
