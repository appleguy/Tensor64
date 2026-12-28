static inline uint32_t count(void)
{
    uint32_t t;
    __asm__ volatile (".set push\n.set noreorder\nmfc0 %0,$9\n"
                      "nop\nnop\nnop\nnop\n.set pop" : "=r"(t) :: "memory");
    return t;
}
