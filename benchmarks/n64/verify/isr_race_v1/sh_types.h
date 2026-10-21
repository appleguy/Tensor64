/* Instrumented shared words. The generated headers (see Makefile `gen`) replace `volatile uint32_t` / `volatile int32_t`
 * with sh_u32 / sh_s32 and change nothing else; every read or write first calls g_hook, which the checker uses to let the
 * ISR / hardware run at that exact access (preemption at every shared access of the production code). */
#ifndef SH_TYPES_H
#define SH_TYPES_H
#include <stdint.h>
extern void (*g_hook)();
template <class T> struct Sh {
    T v;
    T get() const { if (g_hook) g_hook(); return v; }
    void set(T x) { if (g_hook) g_hook(); v = x; }
    operator T() const { return get(); }
    Sh &operator=(T x) { set(x); return *this; }
    Sh &operator=(const Sh &o) { set(o.get()); return *this; }
    T operator++() { T t = get(); set((T)(t + 1)); return (T)(t + 1); }
    T operator--(int) { T t = get(); set((T)(t - 1)); return t; }
};
typedef Sh<uint32_t> sh_u32;
typedef Sh<int32_t> sh_s32;
#endif
