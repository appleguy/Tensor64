#ifndef T64_PWD0_H
#define T64_PWD0_H
#include <stdbool.h>
#include <stdint.h>
#define T64_PWD0_WINDOW 0x000f0028u
#define T64_BOOT_WINDOW 0x03071240u
#define T64_SC64_MODE_FAST 0x53430006u
#define T64_SC64_MODE_OFF 0x53430000u
#define T64_SC64_MODE_ADDR ((volatile uint32_t *)(uintptr_t)(0xa0000000u | 0x1fff0040u))
static inline bool t64_pwd0_arm(void) {
    *T64_SC64_MODE_ADDR = T64_SC64_MODE_FAST;
#ifdef __mips__
    __asm__ volatile("sync" ::: "memory");
#endif
    uint32_t mode = *T64_SC64_MODE_ADDR;
    if ((mode >> 16) == 0x5b06u) {
        __asm__ volatile("t64_pwd0_arm_verified_%=:" ::: "memory");
        return true;
    }
    return false;
}
static inline bool t64_pwd0_disarm(void) {
    *T64_SC64_MODE_ADDR = T64_SC64_MODE_OFF;
#ifdef __mips__
    __asm__ volatile("sync" ::: "memory");
#endif
    return (*T64_SC64_MODE_ADDR >> 16) == 0x5b00u;
}
static inline void t64_pi_write_window(uint32_t v) {
    volatile uint32_t *dom1 = (volatile uint32_t *)(uintptr_t)0xa4600014u;
    dom1[0] = v & 255u;
    dom1[1] = (v >> 8) & 255u;
    dom1[2] = (v >> 16) & 15u;
    dom1[3] = (v >> 24) & 3u;
#ifdef __mips__
    __asm__ volatile("sync" ::: "memory");
#endif
}
static inline bool t64_pwd0_enable(void) {
    if (!t64_pwd0_arm()) return false;
    t64_pi_write_window(T64_PWD0_WINDOW);
    return true;
}
static inline bool t64_pwd0_restore(void) {
    t64_pi_write_window(T64_BOOT_WINDOW);
    return t64_pwd0_disarm();
}
/* Arm fast mode and set PWD0 window. On failed arm, keep boot timing and
 * return false: PWD0 without the arm gives bad reads. Caller must fail. */
static inline bool t64_pwd0_enable_or_boot(void) {
    if (!t64_pwd0_arm()) {
        t64_pi_write_window(T64_BOOT_WINDOW);
        return false;
    }
    t64_pi_write_window(T64_PWD0_WINDOW);
    return true;
}
#endif
