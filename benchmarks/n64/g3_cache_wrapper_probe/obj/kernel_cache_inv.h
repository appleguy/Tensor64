static inline void kernel_cache_inv(void *p, size_t n) {
    x5t(EV_CACHE_BEG, 2);
    uint32_t t = TICKS_READ(); data_cache_hit_invalidate(p, n);
    stream.kernel_cache_ticks += (uint32_t)(TICKS_READ() - t);
    x5t(EV_CACHE_END, 2);
}
